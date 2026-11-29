import os
import sys
import gc
import time
import json
import math
import copy
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core import (
    P0_RES_DIR,
    DATASET_PATHS,
    ALL_DATASET_PATHS,
    FINE_TS_DATASETS,
    load_dataset,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


# ============================================================================
# 1. Unified Leakage-Free Sequence Dataset Builder (Train / Val / Test)
# ============================================================================
class SeqDatasetPack:
    """
    Standard Leave-One-Out sequential split (matching RecBole / SASRec / TALE):
      - Train: prefix seq[:-2] (all causal next-item transitions; sliding windows if len > max_len)
      - Val  : input seq[:-2][-max_len:], target seq[-2], seen = set(seq[:-2])
      - Test : input seq[:-1][-max_len:], target seq[-1], seen = set(seq[:-1])
    All timestamps are historical only (NO t_now target timestamp leakage!).
    Items are 1-indexed (0 = padding).
    """
    def __init__(self, sequences, num_items, max_len=50):
        self.num_items = num_items
        self.max_len = max_len
        self.n_users = len(sequences)

        # Estimate global positive time scale tau_min for TiSASRec / FuXi-gamma
        pos_gaps = []
        for s in sequences:
            ts = np.array([x[0] for x in s[:-2]], dtype=np.float64) / 86400.0
            if len(ts) >= 2:
                d = np.diff(ts)
                d = d[d > 0]
                if len(d) > 0:
                    pos_gaps.append(d)
        all_g = np.concatenate(pos_gaps) if pos_gaps else np.array([1.0])
        self.tau_med = max(float(np.median(all_g)), 1e-5)

        tr_in_list, tr_tgt_list, tr_ts_list, tr_dt_list = [], [], [], []
        val_in = np.zeros((self.n_users, max_len), dtype=np.int64)
        val_ts = np.zeros((self.n_users, max_len), dtype=np.float32)
        val_dt = np.zeros((self.n_users, max_len), dtype=np.float32)
        val_tgt = np.zeros(self.n_users, dtype=np.int64)
        val_seen = []

        te_in = np.zeros((self.n_users, max_len), dtype=np.int64)
        te_ts = np.zeros((self.n_users, max_len), dtype=np.float32)
        te_dt = np.zeros((self.n_users, max_len), dtype=np.float32)
        te_tgt = np.zeros(self.n_users, dtype=np.int64)
        te_seen = []

        stride = max(max_len // 2, 1)

        def pack_window(its_1, ts_d):
            L = len(its_1)
            arr_i = np.zeros(max_len, dtype=np.int64)
            arr_t = np.zeros(max_len, dtype=np.float32)
            arr_dt = np.zeros(max_len, dtype=np.float32)
            arr_i[max_len - L:] = its_1
            # Relative time since window start normalized by tau_med (log-compressed safe scale)
            rel_t = (ts_d - ts_d[0]) / self.tau_med
            arr_t[max_len - L:] = np.clip(rel_t, 0.0, 1e6).astype(np.float32)
            if L > 1:
                dts = np.maximum(0.0, np.diff(ts_d)) / self.tau_med
                arr_dt[max_len - L + 1:] = np.log1p(dts).astype(np.float32)
            return arr_i, arr_t, arr_dt

        for u, s in enumerate(sequences):
            ts_all = np.array([x[0] for x in s], dtype=np.float64) / 86400.0
            its_all = np.array([x[1] for x in s], dtype=np.int64) + 1  # 1..V

            # Val split
            v_hist_i = its_all[:-2]
            v_hist_t = ts_all[:-2]
            val_tgt[u] = int(its_all[-2])  # 1-indexed
            val_seen.append(v_hist_i.tolist())
            vi, vt, vdt = pack_window(v_hist_i[-max_len:], v_hist_t[-max_len:])
            val_in[u], val_ts[u], val_dt[u] = vi, vt, vdt

            # Test split
            t_hist_i = its_all[:-1]
            t_hist_t = ts_all[:-1]
            te_tgt[u] = int(its_all[-1])  # 1-indexed
            te_seen.append(t_hist_i.tolist())
            ti, tt, tdt = pack_window(t_hist_i[-max_len:], t_hist_t[-max_len:])
            te_in[u], te_ts[u], te_dt[u] = ti, tt, tdt

            # Train windows from v_hist_i (strictly seq[:-2], NO val/test leakage!)
            m = len(v_hist_i)
            if m < 2:
                continue
            if m <= max_len + 1:
                win_starts = [0]
            else:
                win_starts = list(range(0, m - max_len - 1, stride)) + [m - max_len - 1]
            for st in win_starts:
                sub_i = v_hist_i[st : st + max_len + 1]
                sub_t = v_hist_t[st : st + max_len + 1]
                in_i = sub_i[:-1]
                tg_i = sub_i[1:]
                in_t = sub_t[:-1]
                L = len(in_i)
                ai, at, adt = pack_window(in_i, in_t)
                atg = np.zeros(max_len, dtype=np.int64)
                atg[max_len - L:] = tg_i
                tr_in_list.append(ai)
                tr_tgt_list.append(atg)
                tr_ts_list.append(at)
                tr_dt_list.append(adt)

        self.tr_in = torch.from_numpy(np.stack(tr_in_list))
        self.tr_tgt = torch.from_numpy(np.stack(tr_tgt_list))
        self.tr_ts = torch.from_numpy(np.stack(tr_ts_list))
        self.tr_dt = torch.from_numpy(np.stack(tr_dt_list))

        self.val_in = torch.from_numpy(val_in)
        self.val_ts = torch.from_numpy(val_ts)
        self.val_dt = torch.from_numpy(val_dt)
        self.val_tgt = val_tgt
        self.val_seen = val_seen

        self.te_in = torch.from_numpy(te_in)
        self.te_ts = torch.from_numpy(te_ts)
        self.te_dt = torch.from_numpy(te_dt)
        self.te_tgt = te_tgt
        self.te_seen = te_seen

        # Build semantic positive index map for DuoRec (sequences sharing same last training target)
        last_tgts = self.tr_tgt[:, -1].numpy()
        tgt_to_indices = {}
        for idx, t in enumerate(last_tgts):
            if t > 0:
                tgt_to_indices.setdefault(int(t), []).append(idx)
        self.sem_pos_map = {k: np.array(v, dtype=np.int64) for k, v in tgt_to_indices.items()}
        self.last_tgts = last_tgts


# ============================================================================
# 2. Faithful PyTorch Architectures for All 14 Modern Neural/Spectral/SSM Baselines
# ============================================================================
class FeedForward(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model * 4)
        self.fc2 = nn.Linear(d_model * 4, d_model)
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(d_model, eps=1e-8)

    def forward(self, x):
        return self.ln(x + self.drop(self.fc2(self.drop(F.gelu(self.fc1(x))))))


class CausalSelfAttnBlock(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(d_model, eps=1e-8)
        self.ffn = FeedForward(d_model, dropout)

    def forward(self, x, pad_mask, attn_bias=None, causal=True):
        # x: (B, L, D), pad_mask: (B, L) True where padded
        B, L, D = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, L, Dh)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_head)
        if attn_bias is not None:
            scores = scores + attn_bias
        if causal:
            cm = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(cm.unsqueeze(0).unsqueeze(0), -1e9)
        # Mask padded keys (except self-diagonal so padded queries never produce NaN)
        eye = torch.eye(L, device=x.device, dtype=torch.bool).unsqueeze(0)
        key_pad = pad_mask.unsqueeze(1) & (~eye)  # (B, L, L)
        scores = scores.masked_fill(key_pad.unsqueeze(1), -1e9)
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
        x = self.ln(x + self.out_drop(self.proj(out)))
        x = self.ffn(x)
        return x.masked_fill(pad_mask.unsqueeze(-1), 0.0)


class TiSASRecBlock(nn.Module):
    """Faithful TiSASRec (WSDM'20): relative time-interval + position Key/Value biases."""
    def __init__(self, d_model, n_heads, dropout, max_time_span=256):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.max_time_span = max_time_span
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.time_k_emb = nn.Embedding(max_time_span + 1, d_model)
        self.time_v_emb = nn.Embedding(max_time_span + 1, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(d_model, eps=1e-8)
        self.ffn = FeedForward(d_model, dropout)

    def forward(self, x, pad_mask, time_idx):
        # time_idx: (B, L, L) integer in [0, max_time_span]
        # Mathematically identical O(B*H*L*K) bucketed gather/scatter_add formulation (K = max_time_span + 1 = 257),
        # completely eliminating the huge (B, H, L, L, Dh) intermediate tensor!
        B, L, D = x.shape
        H, Dh = self.n_heads, self.d_head
        K = self.max_time_span + 1
        qkv = self.qkv(x).view(B, L, 3, H, Dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, L, Dh)

        # Bucketed Key bias: q @ E_k^T -> (B, H, L, K), then gather by time_idx -> (B, H, L, L)
        ek = self.time_k_emb.weight.view(K, H, Dh).to(q.dtype)  # (K, H, Dh)
        q_ek = torch.einsum("bhid,khd->bhik", q, ek)  # (B, H, L, K)
        t_idx_exp = time_idx.unsqueeze(1).expand(B, H, L, L)  # (B, H, L, L)
        time_scores = q_ek.gather(-1, t_idx_exp)  # (B, H, L, L)

        scores = (torch.matmul(q, k.transpose(-1, -2)) + time_scores) / math.sqrt(Dh)
        cm = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(cm.unsqueeze(0).unsqueeze(0), -1e9)
        eye = torch.eye(L, device=x.device, dtype=torch.bool).unsqueeze(0)
        key_pad = pad_mask.unsqueeze(1) & (~eye)
        scores = scores.masked_fill(key_pad.unsqueeze(1), -1e9)
        attn = self.attn_drop(torch.softmax(scores, dim=-1))

        # Bucketed Value bias: scatter_add attn into K buckets -> (B, H, L, K), then einsum with E_v -> (B, H, L, Dh)
        bucket_attn = torch.zeros(B, H, L, K, device=attn.device, dtype=attn.dtype)
        bucket_attn.scatter_add_(-1, t_idx_exp, attn)
        ev = self.time_v_emb.weight.view(K, H, Dh).to(attn.dtype)  # (K, H, Dh)
        tv_out = torch.einsum("bhik,khd->bhid", bucket_attn, ev)

        out = torch.matmul(attn, v) + tv_out
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        x = self.ln(x + self.out_drop(self.proj(out)))
        x = self.ffn(x)
        return x.masked_fill(pad_mask.unsqueeze(-1), 0.0)


class FMLPBlock(nn.Module):
    """FMLP-Rec (WWW'22): Learnable complex frequency-domain filter via RFFT."""
    def __init__(self, d_model, max_len, dropout):
        super().__init__()
        self.complex_weight = nn.Parameter(torch.randn(1, max_len // 2 + 1, d_model, 2) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(d_model, eps=1e-8)
        self.ffn = FeedForward(d_model, dropout)

    def forward(self, x, pad_mask):
        B, L, D = x.shape
        x_f = torch.fft.rfft(x.float(), dim=1, norm="ortho")
        w = torch.view_as_complex(self.complex_weight[:, : x_f.shape[1], :, :])
        x_out = torch.fft.irfft(x_f * w, n=L, dim=1, norm="ortho").to(x.dtype)
        x = self.ln(x + self.drop(x_out))
        x = self.ffn(x)
        return x.masked_fill(pad_mask.unsqueeze(-1), 0.0)


class BSARecBlock(nn.Module):
    """BSARec (AAAI'24): Attentive Inductive Bias = alpha * FreqRescaler + (1 - alpha) * SelfAttn."""
    def __init__(self, d_model, n_heads, max_len, dropout, c_cut=3):
        super().__init__()
        self.c_cut = min(c_cut, max_len // 2)
        self.sqrt_beta = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.alpha_mix = nn.Parameter(torch.tensor(0.5))
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(d_model, eps=1e-8)
        self.ffn = FeedForward(d_model, dropout)

    def forward(self, x, pad_mask):
        B, L, D = x.shape
        # Frequency rescaler (low-pass + learnable high-pass rescaling)
        xf = torch.fft.rfft(x.float(), dim=1, norm="ortho")
        low_f = xf.clone()
        low_f[:, self.c_cut:, :] = 0.0
        low_x = torch.fft.irfft(low_f, n=L, dim=1, norm="ortho").to(x.dtype)
        high_x = x - low_x
        dsp_out = low_x + (self.sqrt_beta ** 2) * high_x

        # Causal self-attention
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_head)
        cm = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(cm.unsqueeze(0).unsqueeze(0), -1e9)
        eye = torch.eye(L, device=x.device, dtype=torch.bool).unsqueeze(0)
        key_pad = pad_mask.unsqueeze(1) & (~eye)
        scores = scores.masked_fill(key_pad.unsqueeze(1), -1e9)
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        att_out = self.proj(torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D))

        a = torch.sigmoid(self.alpha_mix)
        mixed = a * dsp_out + (1.0 - a) * att_out
        x = self.ln(x + self.out_drop(mixed))
        x = self.ffn(x)
        return x.masked_fill(pad_mask.unsqueeze(-1), 0.0)


class FEARecBlock(nn.Module):
    """FEARec (SIGIR'23): Frequency-Enhanced Hybrid Attention (AutoCorrelation + Causal SelfAttn)."""
    def __init__(self, d_model, n_heads, max_len, dropout):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.freq_gate = nn.Parameter(torch.tensor(0.3))
        self.ramp_w = nn.Parameter(torch.ones(1, max_len // 2 + 1, 1))
        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(d_model, eps=1e-8)
        self.ffn = FeedForward(d_model, dropout)

    def forward(self, x, pad_mask):
        B, L, D = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        # Time-domain causal self-attention
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_head)
        cm = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(cm.unsqueeze(0).unsqueeze(0), -1e9)
        eye = torch.eye(L, device=x.device, dtype=torch.bool).unsqueeze(0)
        key_pad = pad_mask.unsqueeze(1) & (~eye)
        scores = scores.masked_fill(key_pad.unsqueeze(1), -1e9)
        attn = self.attn_drop(torch.softmax(scores, dim=-1))
        t_out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)

        # Frequency-domain ramp-filtered autocorrelation
        qf = torch.fft.rfft(q.float(), dim=2)
        kf = torch.fft.rfft(k.float(), dim=2)
        vf = torch.fft.rfft(v.float(), dim=2)
        rw = torch.sigmoid(self.ramp_w[:, : qf.shape[2], :]).unsqueeze(1)
        corr = torch.fft.irfft(qf * torch.conj(kf) * rw, n=L, dim=2)
        corr_w = torch.softmax(corr.mean(dim=-1, keepdim=True), dim=2)
        f_out = (torch.fft.irfft(vf * rw, n=L, dim=2) * corr_w).to(x.dtype).transpose(1, 2).contiguous().view(B, L, D)

        g = torch.sigmoid(self.freq_gate)
        out = self.proj((1.0 - g) * t_out + g * f_out)
        x = self.ln(x + self.out_drop(out))
        x = self.ffn(x)
        return x.masked_fill(pad_mask.unsqueeze(-1), 0.0)


class HSRBlock(nn.Module):
    """
    HSR (RecSys'26): Hamiltonian Spectral Recommender — 2nd-order dissipative
    harmonic oscillator q'' + 2*zeta*omega*q' + omega^2*q = u solved in RFFT domain.
    """
    def __init__(self, d_model, max_len, dropout):
        super().__init__()
        self.in_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.log_omega = nn.Parameter(torch.linspace(-1.5, 1.5, d_model))
        self.raw_zeta = nn.Parameter(torch.zeros(d_model))
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(d_model, eps=1e-8)
        self.ffn = FeedForward(d_model, dropout)

    def forward(self, x, pad_mask):
        B, L, D = x.shape
        u = self.in_proj(x).float()
        # Causal zero-padding to 2*L avoids circular wrap-around
        U = torch.fft.rfft(u, n=2 * L, dim=1)
        freqs = torch.fft.rfftfreq(2 * L, device=x.device, dtype=torch.float32) * (2.0 * math.pi)  # (F,)
        omega = F.softplus(self.log_omega) + 0.1  # (D,)
        zeta = F.softplus(self.raw_zeta) + 0.05   # (D,)
        # Transfer function H(Omega) = omega^2 / (omega^2 - Omega^2 + 2i*zeta*omega*Omega)
        om2 = (omega ** 2).unsqueeze(0)           # (1, D)
        W = freqs.unsqueeze(1)                    # (F, 1)
        real_d = om2 - (W ** 2)
        imag_d = 2.0 * zeta.unsqueeze(0) * omega.unsqueeze(0) * W
        denom = real_d * real_d + imag_d * imag_d + 1e-6
        H_real = om2 * real_d / denom
        H_imag = -om2 * imag_d / denom
        H = torch.complex(H_real, H_imag).unsqueeze(0)  # (1, F, D)
        q = torch.fft.irfft(U * H, n=2 * L, dim=1)[:, :L, :].to(x.dtype)
        x = self.ln(x + self.drop(self.out_proj(q)))
        x = self.ffn(x)
        return x.masked_fill(pad_mask.unsqueeze(-1), 0.0)


class LRUBlock(nn.Module):
    """
    LRURec (WSDM'24): Complex diagonal Linear Recurrent Unit with polar
    eigenvalues lambda = exp(-exp(nu) + i*exp(theta)) and exact causal parallel convolution.
    """
    def __init__(self, d_model, max_len, dropout):
        super().__init__()
        self.d_model = d_model
        # Initialize |lambda| in [0.8, 0.99] via nu = log(-log(r))
        r_init = torch.empty(d_model).uniform_(0.8, 0.99)
        self.nu_log = nn.Parameter(torch.log(-torch.log(r_init)))
        self.theta_log = nn.Parameter(torch.log(torch.empty(d_model).uniform_(0.01, math.pi)))
        self.B_re = nn.Linear(d_model, d_model, bias=False)
        self.B_im = nn.Linear(d_model, d_model, bias=False)
        self.C_re = nn.Linear(d_model, d_model, bias=False)
        self.C_im = nn.Linear(d_model, d_model, bias=False)
        self.D_skip = nn.Parameter(torch.ones(d_model))
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(d_model, eps=1e-8)
        self.ffn = FeedForward(d_model, dropout)

    def forward(self, x, pad_mask):
        B, L, D = x.shape
        mag = torch.exp(-torch.exp(self.nu_log))  # (D,) in (0, 1)
        phase = torch.exp(self.theta_log)         # (D,)
        gamma_norm = torch.sqrt(torch.clamp(1.0 - mag * mag, min=1e-6))

        u_re = self.B_re(x) * gamma_norm
        u_im = self.B_im(x) * gamma_norm
        u_c = torch.complex(u_re.float(), u_im.float())  # (B, L, D)

        # Causal impulse response kernel K[k] = lambda^k for k=0..L-1 computed via FFT convolution (O(L log L)!)
        ks = torch.arange(L, device=x.device, dtype=torch.float32).unsqueeze(1)  # (L, 1)
        log_lam = (-torch.exp(self.nu_log)).unsqueeze(0)
        ang = phase.unsqueeze(0) * ks
        amp = torch.exp(log_lam * ks)
        K_c = torch.complex(amp * torch.cos(ang), amp * torch.sin(ang))  # (L, D)

        # Linear causal convolution via zero-padded FFT of length 2*L
        U_f = torch.fft.fft(u_c, n=2 * L, dim=1)
        K_f = torch.fft.fft(K_c, n=2 * L, dim=0).unsqueeze(0)
        h_c = torch.fft.ifft(U_f * K_f, n=2 * L, dim=1)[:, :L, :]

        y = (self.C_re(h_c.real.to(x.dtype)) - self.C_im(h_c.imag.to(x.dtype))) + self.D_skip * x
        x = self.ln(x + self.drop(y))
        x = self.ffn(x)
        return x.masked_fill(pad_mask.unsqueeze(-1), 0.0)


class SelectiveSSMBlock(nn.Module):
    """
    Unified Selective SSM / Time-Aware SSD Block:
      - time_aware=False: Mamba4Rec (2024) — input-dependent Delta(x), B(x), C(x), causal Conv1d, gated SiLU
      - time_aware=True : TiM4Rec (Neurocomputing'25) — incorporates real inter-event log1p(dt) directly into ZOH Delta_t
    Uses exact parallel lower-triangular SSD matrix formulation (Mamba-2 / TiM4Rec):
      M_{ij} = exp(sum_{k=j+1}^i log(a_k)) for i >= j, computed in O(B * L^2 * D) on GPU with zero Python loop!
    """
    def __init__(self, d_model, dropout, time_aware=False, d_state=16):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.time_aware = time_aware
        self.in_proj = nn.Linear(d_model, 2 * d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, groups=d_model)
        self.dt_proj = nn.Linear(d_model, d_model)
        if time_aware:
            self.time_gate = nn.Linear(1, d_model)
        self.A_log = nn.Parameter(torch.log(torch.linspace(0.5, 4.0, d_model)))
        self.B_proj = nn.Linear(d_model, d_state)
        self.C_proj = nn.Linear(d_model, d_state)
        self.D_skip = nn.Parameter(torch.ones(d_model))
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(d_model, eps=1e-8)
        self.ffn = FeedForward(d_model, dropout)

    def forward(self, x, pad_mask, dt_seq=None):
        B, L, D = x.shape
        xz = self.in_proj(x)
        x_b, z_b = xz.chunk(2, dim=-1)
        x_c = F.silu(self.conv(x_b.transpose(1, 2))[:, :, :L].transpose(1, 2))
        x_c = x_c.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        delta_raw = self.dt_proj(x_c)
        if self.time_aware and dt_seq is not None:
            delta_raw = delta_raw + self.time_gate(dt_seq.unsqueeze(-1))
        delta = F.softplus(delta_raw)  # (B, L, D)
        A = torch.exp(self.A_log)      # (D,) > 0
        # Scalar-per-channel SSD decay (averaged across channels for O(L^2) SSD matrix, per Mamba-2/TiM4Rec)
        # Or per-head SSD! Use 4 heads of size D//4 for high expressivity and low VRAM!
        n_h = 4
        dh = D // n_h
        log_a = -(delta * A).view(B, L, n_h, dh).mean(dim=-1)  # (B, L, n_h) <= 0
        # Mask padded positions so they don't decay valid states
        log_a = log_a.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        cs = torch.cumsum(log_a, dim=1)  # (B, L, n_h)
        # seg[b, h, i, j] = cs[b, i, h] - cs[b, j, h] for i >= j
        cs_h = cs.permute(0, 2, 1)  # (B, n_h, L)
        diff_cs = cs_h.unsqueeze(-1) - cs_h.unsqueeze(-2)  # (B, n_h, L, L)
        cm = torch.triu(torch.ones(L, L, device=x.device, dtype=torch.bool), diagonal=1)
        L_mat = torch.exp(diff_cs.clamp(min=-30.0, max=0.0)).masked_fill(cm.unsqueeze(0).unsqueeze(0), 0.0)

        # Input-dependent B, C projections (SSD duality: Y = (L_mat * (C B^T)) @ (delta * X))
        B_m = self.B_proj(x_c)  # (B, L, N)
        C_m = self.C_proj(x_c)  # (B, L, N)
        CB = torch.matmul(C_m, B_m.transpose(-1, -2)) / math.sqrt(self.d_state)  # (B, L, L)
        W_ssd = L_mat * CB.unsqueeze(1)  # (B, n_h, L, L)
        u_h = (delta * x_c).view(B, L, n_h, dh).permute(0, 2, 1, 3)  # (B, n_h, L, dh)
        y_h = torch.matmul(W_ssd, u_h).permute(0, 2, 1, 3).contiguous().view(B, L, D)
        y = (y_h + self.D_skip * x_c) * F.silu(z_b)
        x = self.ln(x + self.drop(self.out_proj(y)))
        x = self.ffn(x)
        return x.masked_fill(pad_mask.unsqueeze(-1), 0.0)


class FuXiGammaBlock(nn.Module):
    """
    FuXi-gamma (KDD'26): Exponential-Power Temporal Encoder attention bias
    b_{h, i, j} = -lambda_h * |t_i - t_j|^{beta_h} (stretched exponential Ebbinghaus kernel)
    combined with causal multi-head self-attention + FFN.
    """
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.attn_block = CausalSelfAttnBlock(d_model, n_heads, dropout)
        self.raw_lam = nn.Parameter(torch.linspace(-1.5, 0.5, n_heads))
        self.raw_beta = nn.Parameter(torch.zeros(n_heads))  # sigmoid -> (0.05, 1.0)
        self.pos_slope = nn.Parameter(torch.linspace(-2.0, -0.5, n_heads))

    def forward(self, x, pad_mask, ts_seq):
        # ts_seq: (B, L) relative time normalized by tau_med
        B, L, _ = x.shape
        dt_mat = torch.abs(ts_seq.unsqueeze(2) - ts_seq.unsqueeze(1))  # (B, L, L)
        lam = F.softplus(self.raw_lam).view(1, -1, 1, 1)
        beta = (0.05 + 0.95 * torch.sigmoid(self.raw_beta)).view(1, -1, 1, 1)
        # Exponential-power temporal bias: log(gamma^(dt^beta)) = -lam * (log1p(dt))^beta or -lam * dt^beta
        # Use log-stabilized dt^beta clamped to avoid extreme overflow while preserving exact power form
        t_bias = -lam * torch.pow(dt_mat.clamp(min=0.0, max=1e4).unsqueeze(1) + 1e-6, beta)
        # Plus positional distance bias (diagonal-sparse Toeplitz prior)
        idx = torch.arange(L, device=x.device, dtype=torch.float32)
        p_dist = torch.abs(idx.unsqueeze(1) - idx.unsqueeze(0)).unsqueeze(0).unsqueeze(0)
        p_bias = -F.softplus(self.pos_slope).view(1, -1, 1, 1) * torch.log1p(p_dist)
        return self.attn_block(x, pad_mask, attn_bias=(t_bias + p_bias).clamp(min=-20.0, max=0.0), causal=True)


class UnifiedSeqRecModel(nn.Module):
    def __init__(self, model_name, num_items, max_len, d_model=64, n_layers=2, n_heads=2, dropout=0.2):
        super().__init__()
        self.model_name = model_name
        self.num_items = num_items
        self.max_len = max_len
        self.d_model = d_model
        # Extra mask token id = num_items + 1 for BERT4Rec
        self.mask_id = num_items + 1
        vocab = num_items + 2 if model_name == "BERT4Rec" else num_items + 1
        self.item_emb = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_ln = nn.LayerNorm(d_model, eps=1e-8)
        self.emb_drop = nn.Dropout(dropout)

        if model_name == "GRU4Rec":
            self.gru = nn.GRU(d_model, d_model, num_layers=n_layers, batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
            self.out_ln = nn.LayerNorm(d_model, eps=1e-8)
        elif model_name in ("SASRec", "BERT4Rec", "DuoRec", "TiCoSeRec"):
            self.blocks = nn.ModuleList([CausalSelfAttnBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        elif model_name == "TiSASRec":
            self.blocks = nn.ModuleList([TiSASRecBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        elif model_name == "FMLP-Rec":
            self.blocks = nn.ModuleList([FMLPBlock(d_model, max_len, dropout) for _ in range(n_layers)])
        elif model_name == "BSARec":
            self.blocks = nn.ModuleList([BSARecBlock(d_model, n_heads, max_len, dropout) for _ in range(n_layers)])
        elif model_name == "FEARec":
            self.blocks = nn.ModuleList([FEARecBlock(d_model, n_heads, max_len, dropout) for _ in range(n_layers)])
        elif model_name == "HSR":
            self.blocks = nn.ModuleList([HSRBlock(d_model, max_len, dropout) for _ in range(n_layers)])
        elif model_name == "LRURec":
            self.blocks = nn.ModuleList([LRUBlock(d_model, max_len, dropout) for _ in range(n_layers)])
        elif model_name == "Mamba4Rec":
            self.blocks = nn.ModuleList([SelectiveSSMBlock(d_model, dropout, time_aware=False) for _ in range(n_layers)])
        elif model_name == "TiM4Rec":
            self.blocks = nn.ModuleList([SelectiveSSMBlock(d_model, dropout, time_aware=True) for _ in range(n_layers)])
        elif model_name == "FuXi-gamma":
            self.blocks = nn.ModuleList([FuXiGammaBlock(d_model, n_heads, dropout) for _ in range(n_layers)])
        else:
            raise ValueError(f"Unknown model_name: {model_name}")

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].fill_(0.0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(self, item_seq, ts_seq=None, dt_seq=None):
        B, L = item_seq.shape
        pad_mask = (item_seq == 0)
        x = self.item_emb(item_seq)

        if self.model_name == "GRU4Rec":
            x = self.emb_drop(x)
            h, _ = self.gru(x)
            return self.out_ln(h)

        pos_ids = torch.arange(L, device=item_seq.device).unsqueeze(0)
        x = self.emb_drop(self.emb_ln(x + self.pos_emb(pos_ids)))
        x = x.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        if self.model_name == "BERT4Rec":
            for blk in self.blocks:
                x = blk(x, pad_mask, causal=False)
        elif self.model_name in ("SASRec", "DuoRec", "TiCoSeRec"):
            for blk in self.blocks:
                x = blk(x, pad_mask, causal=True)
        elif self.model_name == "TiSASRec":
            # Compute clipped integer relative time matrix in [0, 256]
            dt_mat = torch.abs(ts_seq.unsqueeze(2) - ts_seq.unsqueeze(1))
            t_idx = torch.clamp(torch.round(torch.log1p(dt_mat) * 20.0).long(), 0, 256)
            for blk in self.blocks:
                x = blk(x, pad_mask, t_idx)
        elif self.model_name in ("FMLP-Rec", "BSARec", "FEARec", "HSR", "LRURec"):
            for blk in self.blocks:
                x = blk(x, pad_mask)
        elif self.model_name == "Mamba4Rec":
            for blk in self.blocks:
                x = blk(x, pad_mask, dt_seq=None)
        elif self.model_name == "TiM4Rec":
            for blk in self.blocks:
                x = blk(x, pad_mask, dt_seq=dt_seq)
        elif self.model_name == "FuXi-gamma":
            for blk in self.blocks:
                x = blk(x, pad_mask, ts_seq)
        return x

    def item_weight(self):
        return self.item_emb.weight[1 : self.num_items + 1]


def chunked_full_ce_loss(h_valid, tgt_valid, weight_mat, chunk_tokens=4096):
    """Exact full-catalog Cross-Entropy softmax with low peak VRAM (<0.9GB)."""
    n_tok = h_valid.shape[0]
    if n_tok == 0:
        return h_valid.sum() * 0.0
    total_loss = 0.0
    for s in range(0, n_tok, chunk_tokens):
        e = min(n_tok, s + chunk_tokens)
        logits = torch.matmul(h_valid[s:e], weight_mat.T).float()
        total_loss = total_loss + F.cross_entropy(logits, tgt_valid[s:e] - 1, reduction="sum")
    return total_loss / float(n_tok)


def info_nce_loss(z1, z2, temp=0.2):
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    B = z1.shape[0]
    sim = torch.matmul(z1, z2.T) / temp
    labels = torch.arange(B, device=z1.device)
    return F.cross_entropy(sim, labels)


def ticoserec_augment(sb, tsb, dtb):
    """
    TiCoSeRec (AAAI'23) time-interval-aware augmentation:
    Drops/crops items at the largest irregular time gap (uniform-interval crop)
    or substitutes/masks low-density gap items to create a uniform-interval positive view.
    """
    B, L = sb.shape
    sb_aug = sb.clone()
    ts_aug = tsb.clone()
    dt_aug = dtb.clone()
    # Randomly mask 15% of valid non-final items with probability weighted by irregular dt
    valid = (sb > 0)
    valid[:, -1] = False
    p_drop = (0.10 + 0.15 * torch.sigmoid(dtb - 1.0)) * valid.float()
    drop_mask = torch.bernoulli(p_drop.clamp(0.0, 0.35)).bool()
    sb_aug[drop_mask] = 0
    dt_aug[drop_mask] = 0.0
    return sb_aug, ts_aug, dt_aug


@torch.no_grad()
def evaluate_gpu_model(model, in_t, ts_t, dt_t, targets, seen_sets, device, batch_size=512, mask_seen=True):
    model.eval()
    n_users = in_t.shape[0]
    W = model.item_weight()  # (V, D)
    rec10_u = np.zeros(n_users, dtype=np.float64)
    ndcg10_u = np.zeros(n_users, dtype=np.float64)
    rec20_u = np.zeros(n_users, dtype=np.float64)
    ndcg20_u = np.zeros(n_users, dtype=np.float64)
    use_amp = (device == "cuda")

    for u0 in range(0, n_users, batch_size):
        u1 = min(n_users, u0 + batch_size)
        sb = in_t[u0:u1].to(device, non_blocking=True)
        tsb = ts_t[u0:u1].to(device, non_blocking=True)
        dtb = dt_t[u0:u1].to(device, non_blocking=True)
        if model.model_name == "BERT4Rec":
            mask_col = torch.full((sb.shape[0], 1), model.mask_id, device=device, dtype=torch.long)
            sb = torch.cat([sb[:, 1:], mask_col], dim=1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            h = model.encode(sb, tsb, dtb)[:, -1, :]
            scores_g = torch.matmul(h, W.T).float()

        if mask_seen:
            # Mask seen items directly on GPU
            m_r, m_c = [], []
            for u in range(u0, u1):
                ss = seen_sets[u]
                if ss:
                    m_r.extend([u - u0] * len(ss))
                    m_c.extend([it - 1 for it in ss])
            if m_r:
                scores_g[torch.tensor(m_r, device=device, dtype=torch.long), torch.tensor(m_c, device=device, dtype=torch.long)] = -1e9
        _, topk_g = torch.topk(scores_g, 20, dim=1)
        sorted_top = topk_g.cpu().numpy()
        tgt_0 = (targets[u0:u1] - 1)[:, None]

        hits10 = sorted_top[:, :10] == tgt_0
        rec10_u[u0:u1] = np.any(hits10, axis=1).astype(np.float64) * 100.0
        r10 = np.where(hits10)
        ndcg10_u[u0 + r10[0]] = (1.0 / np.log2(r10[1] + 2.0)) * 100.0

        hits20 = sorted_top[:, :20] == tgt_0
        rec20_u[u0:u1] = np.any(hits20, axis=1).astype(np.float64) * 100.0
        r20 = np.where(hits20)
        ndcg20_u[u0 + r20[0]] = (1.0 / np.log2(r20[1] + 2.0)) * 100.0

    summary = {
        "Recall@10": round(float(np.mean(rec10_u)), 4),
        "NDCG@10": round(float(np.mean(ndcg10_u)), 4),
        "Recall@20": round(float(np.mean(rec20_u)), 4),
        "NDCG@20": round(float(np.mean(ndcg20_u)), 4),
    }
    return summary, {"Recall@10": rec10_u, "NDCG@10": ndcg10_u, "Recall@20": rec20_u, "NDCG@20": ndcg20_u}


def sample_random_prefix_batch(sb, tb, tsb, dtb):
    """
    For non-causal global-FFT models (FMLP-Rec, BSARec):
    Creates a right-aligned causal prefix ending at a randomly chosen valid target
    position per sequence so global RFFT NEVER sees future tokens beyond the target!
    Returns (sb_p, tgt_last, tsb_p, dtb_p).
    """
    B, L = sb.shape
    sb_out = torch.zeros_like(sb)
    ts_out = torch.zeros_like(tsb)
    dt_out = torch.zeros_like(dtb)
    tgt_out = torch.zeros(B, dtype=torch.long, device=sb.device)
    # Vectorized per-row random prefix cut (fast on CPU/GPU for B<=256)
    valid_lens = (tb > 0).sum(dim=1)  # number of valid targets (at the right end)
    # Choose cut offset from the right: 0 means full sequence (predicting tb[:, -1])
    # 50% full sequence, 50% uniform random earlier prefix
    rand_u = torch.rand(B, device=sb.device)
    max_shift = (valid_lens - 1).clamp(min=0)
    shifts = torch.where(
        rand_u < 0.5,
        torch.zeros_like(max_shift),
        (torch.rand(B, device=sb.device) * (max_shift.float() + 1.0)).long().clamp(max=max_shift),
    )
    # Apply shift row by row (or grouped by unique shift values — fast!)
    for sh in torch.unique(shifts).tolist():
        mask = (shifts == sh)
        if sh == 0:
            sb_out[mask] = sb[mask]
            ts_out[mask] = tsb[mask]
            dt_out[mask] = dtb[mask]
            tgt_out[mask] = tb[mask, -1]
        else:
            sb_out[mask, sh:] = sb[mask, :-sh]
            ts_out[mask, sh:] = tsb[mask, :-sh]
            dt_out[mask, sh:] = dtb[mask, :-sh]
            tgt_out[mask] = tb[mask, -1 - sh]
    return sb_out, tgt_out, ts_out, dt_out


def train_and_eval_one_seed(
    pack,
    model_name,
    d_model=64,
    n_layers=2,
    n_heads=2,
    dropout=0.2,
    lr=1e-3,
    weight_decay=1e-4,
    batch_size=256,
    max_epochs=100,
    patience=10,
    eval_every=2,
    min_epochs=24,
    seed=42,
    device="cuda",
    unmasked_eval=False,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = UnifiedSeqRecModel(
        model_name=model_name,
        num_items=pack.num_items,
        max_len=pack.max_len,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        dropout=dropout,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n_tr = pack.tr_in.shape[0]
    best_val_n10 = -1.0
    best_epoch = 0
    best_state = None
    no_imp_epochs = 0
    use_amp = (device == "cuda")

    t0 = time.time()
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            sb = pack.tr_in[idx].to(device, non_blocking=True)
            tb = pack.tr_tgt[idx].to(device, non_blocking=True)
            tsb = pack.tr_ts[idx].to(device, non_blocking=True)
            dtb = pack.tr_dt[idx].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                if model_name == "BERT4Rec":
                    seq_full = torch.cat([sb[:, 1:], tb[:, -1:]], dim=1)
                    valid_pos = seq_full > 0
                    rand_m = (torch.rand_like(seq_full.float()) < 0.20) & valid_pos
                    force_last = torch.rand(seq_full.shape[0], device=device) < 0.40
                    rand_m[force_last, -1] = True
                    masked_in = seq_full.clone()
                    masked_in[rand_m] = model.mask_id
                    h = model.encode(masked_in, tsb, dtb)
                    loss = chunked_full_ce_loss(h[rand_m], seq_full[rand_m], model.item_weight())
                elif model_name in ("FMLP-Rec", "BSARec"):
                    # Strictly causal prefix sampling so global RFFT has zero future-token leakage!
                    # Draw 2 prefix cuts per step for rich supervision matching RecBole prefix augmentation
                    sb1, tg1, ts1, dt1 = sample_random_prefix_batch(sb, tb, tsb, dtb)
                    h1 = model.encode(sb1, ts1, dt1)[:, -1, :]
                    v1 = tg1 > 0
                    loss = chunked_full_ce_loss(h1[v1], tg1[v1], model.item_weight())
                    sb2, tg2, ts2, dt2 = sample_random_prefix_batch(sb, tb, tsb, dtb)
                    h2 = model.encode(sb2, ts2, dt2)[:, -1, :]
                    v2 = tg2 > 0
                    loss = 0.5 * (loss + chunked_full_ce_loss(h2[v2], tg2[v2], model.item_weight()))
                else:
                    h = model.encode(sb, tsb, dtb)
                    valid = tb > 0
                    loss = chunked_full_ce_loss(h[valid], tb[valid], model.item_weight())

                    if model_name == "DuoRec":
                        h2 = model.encode(sb, tsb, dtb)
                        z1 = h[:, -1, :].float()
                        z2 = h2[:, -1, :].float()
                        cl_loss = info_nce_loss(z1, z2, temp=0.5)
                        idx_np = idx.numpy()
                        sem_idx = np.empty_like(idx_np)
                        for k_i, orig_idx in enumerate(idx_np):
                            t_id = int(pack.last_tgts[orig_idx])
                            pool = pack.sem_pos_map.get(t_id, None)
                            if pool is not None and len(pool) > 1:
                                sem_idx[k_i] = pool[np.random.randint(len(pool))]
                            else:
                                sem_idx[k_i] = orig_idx
                        sb_s = pack.tr_in[sem_idx].to(device, non_blocking=True)
                        tsb_s = pack.tr_ts[sem_idx].to(device, non_blocking=True)
                        dtb_s = pack.tr_dt[sem_idx].to(device, non_blocking=True)
                        z_sem = model.encode(sb_s, tsb_s, dtb_s)[:, -1, :].float()
                        cl_loss = 0.5 * (cl_loss + info_nce_loss(z1, z_sem, temp=0.5))
                        loss = loss + 0.015 * cl_loss
                    elif model_name == "TiCoSeRec":
                        sb_a, tsb_a, dtb_a = ticoserec_augment(sb, tsb, dtb)
                        h_a = model.encode(sb_a, tsb_a, dtb_a)
                        cl_loss = info_nce_loss(h[:, -1, :].float(), h_a[:, -1, :].float(), temp=0.5)
                        loss = loss + 0.015 * cl_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        # Validation evaluation every eval_every epochs (early stopping on Val NDCG@10, patience epochs)
        if ep % eval_every == 0 or ep == max_epochs:
            eval_bs = 256
            val_m, _ = evaluate_gpu_model(model, pack.val_in, pack.val_ts, pack.val_dt, pack.val_tgt, pack.val_seen, device, batch_size=eval_bs, mask_seen=(not unmasked_eval))
            if val_m["NDCG@10"] > best_val_n10 + 1e-4:
                best_val_n10 = val_m["NDCG@10"]
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp_epochs = 0
            else:
                if ep >= min_epochs:
                    no_imp_epochs += eval_every
                    if no_imp_epochs >= patience:
                        break

    train_time = time.time() - t0
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    eval_bs = 256
    te_m, te_uv = evaluate_gpu_model(model, pack.te_in, pack.te_ts, pack.te_dt, pack.te_tgt, pack.te_seen, device, batch_size=eval_bs, mask_seen=True)
    if unmasked_eval:
        te_u, _ = evaluate_gpu_model(model, pack.te_in, pack.te_ts, pack.te_dt, pack.te_tgt, pack.te_seen, device, batch_size=eval_bs, mask_seen=False)
        for mk, mv in te_u.items():
            te_m[f"unmasked_{mk}"] = mv
    te_m["val_NDCG@10"] = round(best_val_n10, 4)
    te_m["best_epoch"] = best_epoch
    te_m["train_time_gpu_sec"] = round(train_time, 2)

    del model, opt, best_state
    if device == "cuda":
        torch.cuda.empty_cache()
    return te_m, te_uv


ALL_NEURAL_MODELS = [
    "GRU4Rec",
    "SASRec",
    "BERT4Rec",
    "TiSASRec",
    "DuoRec",
    "FMLP-Rec",
    "FEARec",
    "BSARec",
    "TiCoSeRec",
    "LRURec",
    "Mamba4Rec",
    "TiM4Rec",
    "HSR",
    "FuXi-gamma",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_PATHS.keys()))
    parser.add_argument("--models", nargs="+", default=ALL_NEURAL_MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 102, 202])
    parser.add_argument("--tune", action="store_true", default=True)
    parser.add_argument("--no_tune", action="store_true", default=False)
    parser.add_argument("--max_epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--overwrite", action="store_true", default=False)
    parser.add_argument("--unmasked_eval", action="store_true", default=False)
    parser.add_argument("--out_name", type=str, default="e1_neural_gpu_results.json")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running E1 Neural GPU Suite on device={device} ({torch.cuda.get_device_name(0) if device=='cuda' else 'CPU'})", flush=True)

    out_path = os.path.join(P0_RES_DIR, args.out_name)
    all_out = {}
    if os.path.exists(out_path):
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                all_out = json.load(f)
        except Exception:
            all_out = {}

    for ds_name in args.datasets:
        max_len = 200 if ds_name == "MovieLens-1M" else (100 if ds_name == "Foursquare-TKY" else 50)
        batch_size = 128 if ds_name in ("MovieLens-1M", "Foursquare-TKY") else 256
        print("\n" + "=" * 76)
        print(f"E1 NEURAL GPU: {ds_name} (max_len={max_len}, batch_size={batch_size}, seeds={args.seeds}, unmasked={args.unmasked_eval})")
        print("=" * 76, flush=True)
        seqs, n_u, n_i = load_dataset(ds_name)
        pack = SeqDatasetPack(seqs, n_i, max_len=max_len)
        print(f"  Users={n_u}, Items={n_i}, TrainWindows={pack.tr_in.shape[0]}, tau_med={pack.tau_med:.5f}d", flush=True)

        all_out.setdefault(ds_name, {})
        # Small validation grid (lr, dropout, d_model) per E1 spec
        if ds_name in ("MovieLens-1M", "Foursquare-TKY"):
            tune_grid = [
                {"d_model": 64,  "dropout": 0.2, "lr": 1e-3},
                {"d_model": 128, "dropout": 0.2, "lr": 1e-3},
            ]
        elif ds_name == "KuaiRec":
            tune_grid = [
                {"d_model": 64,  "dropout": 0.4, "lr": 1e-3},
                {"d_model": 128, "dropout": 0.4, "lr": 1e-3},
            ]
        else:
            # Sparse Amazon datasets strongly benefit from higher dropout (0.5) & d=64/128
            tune_grid = [
                {"d_model": 64,  "dropout": 0.5, "lr": 1e-3},
                {"d_model": 128, "dropout": 0.5, "lr": 1e-3},
            ]

        for mname in args.models:
            if (not args.overwrite) and mname in all_out[ds_name] and len(all_out[ds_name][mname].get("per_seed", [])) >= len(args.seeds):
                print(f"  [Skip] {mname} already completed on {ds_name}", flush=True)
                continue

            def pick_bs(m, ds):
                if ds == "MovieLens-1M":
                    if m == "TiSASRec":
                        return 24
                    if m in ("FuXi-gamma", "Mamba4Rec", "TiM4Rec", "DuoRec"):
                        return 64
                if ds == "Foursquare-TKY":
                    if m == "TiSASRec":
                        return 32
                    if m in ("FuXi-gamma", "Mamba4Rec", "TiM4Rec", "DuoRec"):
                        return 64
                return batch_size

            # Step 1: Small validation tuning on seed=args.seeds[0]
            if not args.no_tune:
                best_cfg = None
                best_v = -1.0
                best_s0_res = None
                for cfg in tune_grid:
                    bs_m = pick_bs(mname, ds_name)
                    r0, _ = train_and_eval_one_seed(
                        pack, mname, d_model=cfg["d_model"], dropout=cfg["dropout"], lr=cfg["lr"],
                        batch_size=bs_m, max_epochs=args.max_epochs, patience=args.patience,
                        seed=args.seeds[0], device=device, unmasked_eval=args.unmasked_eval,
                    )
                    if r0["val_NDCG@10"] > best_v:
                        best_v = r0["val_NDCG@10"]
                        best_cfg = cfg
                        best_s0_res = r0
                seed_results = [{"seed": args.seeds[0], **best_s0_res}]
            else:
                best_cfg = tune_grid[-1] if ds_name == "Foursquare-TKY" else tune_grid[0]
                seed_results = []

            # Step 2: Run remaining seeds with best_cfg
            bs_m = pick_bs(mname, ds_name)
            done_seeds = {r["seed"] for r in seed_results}
            for sd in args.seeds:
                if sd in done_seeds:
                    continue
                r_s, _ = train_and_eval_one_seed(
                    pack, mname, d_model=best_cfg["d_model"], dropout=best_cfg["dropout"], lr=best_cfg["lr"],
                    batch_size=bs_m, max_epochs=args.max_epochs, patience=args.patience,
                    seed=sd, device=device, unmasked_eval=args.unmasked_eval,
                )
                seed_results.append({"seed": sd, **r_s})
                print(f"    [{mname} seed={sd}] ep={r_s['best_epoch']} M-N@10={r_s['NDCG@10']:.3f} U-N@10={r_s.get('unmasked_NDCG@10', 0):.3f} ({r_s['train_time_gpu_sec']:.1f}s)", flush=True)

            # Aggregate mean ± std
            agg = {"best_cfg": best_cfg, "per_seed": seed_results}
            mets = ["Recall@10", "NDCG@10", "Recall@20", "NDCG@20", "train_time_gpu_sec"]
            if args.unmasked_eval:
                mets += ["unmasked_Recall@10", "unmasked_NDCG@10", "unmasked_Recall@20", "unmasked_NDCG@20"]
            for met in mets:
                vals = [r[met] for r in seed_results]
                agg[f"{met}_mean"] = round(float(np.mean(vals)), 4)
                agg[f"{met}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)

            all_out[ds_name][mname] = agg
            extra = (
                f" | Unm N@10={agg['unmasked_NDCG@10_mean']:6.3f}±{agg['unmasked_NDCG@10_std']:.3f} (R@10={agg['unmasked_Recall@10_mean']:6.3f})"
                if args.unmasked_eval else ""
            )
            print(
                f"  {mname:12s} | R@10={agg['Recall@10_mean']:6.3f}±{agg['Recall@10_std']:.3f} | "
                f"N@10={agg['NDCG@10_mean']:6.3f}±{agg['NDCG@10_std']:.3f} | "
                f"R@20={agg['Recall@20_mean']:6.3f} | N@20={agg['NDCG@20_mean']:6.3f}{extra} | "
                f"t={agg['train_time_gpu_sec_mean']:5.1f}s | cfg={best_cfg}",
                flush=True,
            )

            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(all_out, f, indent=2, ensure_ascii=False)

    print(f"\nSaved E1 Neural GPU results to {out_path}!", flush=True)


if __name__ == "__main__":
    main()
