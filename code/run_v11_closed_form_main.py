"""
V11 Closed-Form Main Experiment Suite (DMKD Reproducibility Suite)
===================================================================================
Addresses M1, M2, M4, M9 directly without modifying any V3..V10 outputs:

  1. Two-Stage Temporal Validation (fixes validation-test distribution shift):
     - Primary GTS_90 (T_val = P80, T_cut = P90): val trains <= P80 and predicts
       first interaction in (P80, P90]; test trains <= P90 and predicts first
       interaction in > P90. Likewise GTS_85 (P75->P85) & GTS_80 (P70->P80).
     - Legacy LOO preserved strictly for Pitfall-3 comparison & 4-step decomposition.
  2. Aligned Upper Scale Grids Including inf (M4):
     - TAU_GRID_6 = 5 finite log-spaced scales + None (infinity / zero decay).
     - Positional grids matched in cardinality (6x6) including None (infinity):
       POS_TR_HORIZONS = [2, 5, 10, 20, 50, inf], POS_INF_TUNE = [1, 2, 5, 20, 50, inf].
     - Also records finite-cap sensitivity controls (Positional_FiniteCap vs Both_FiniteCap).
  3. Warm-Target Subset & Exact 4-Step Additive LOO -> GTS_90 Decomposition (M1):
     - Reports test cold-item %, repeat %, warm-target counts, median gaps.
     - Computes ALL 7-kernel GTS_90 metrics & TOST on BOTH Full and Warm-Target subsets.
     - Verifies exact identity Step0 + d_cohort + d_target_gap + d_future_leak + d_cold == Step4.
  4. Unified Mean-Targeted Statistical Engine + MDE / Power + Holm Families F1-F3 (M2, M9):
     - Paired two-sided t-test + 5,000-resample bootstrap CIs + Cohen's d_z + t-TOST
       (with Wilcoxon stored strictly as archival rank-robustness check in Supp S2).
     - Reports analytical MDE80% (abs pp & rel %) and TOST Power at mu_d = 0 for
       delta_abs = 0.50 pp, delta_rel = 2%, and delta_rel = 5%.
     - Computes explicit Holm-Bonferroni adjusted p-values for Families F1, F2, F3.
  5. Pitfalls 1-3, Retuned t_now Leakage Audit, Q24 Audit, SLIST, Personal-Freq, ACT-R,
     and TALE_ML + ACT-R under temporal validation.

Outputs incrementally to p0_experiments/results/v11_closed_form_results.json.
"""

import argparse
import gc
import json
import math
import os
import time
import numpy as np
import scipy.sparse as sp
from scipy.stats import t as student_t
from scipy.stats import ttest_1samp, wilcoxon
import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from core import (
    P0_RES_DIR,
    FINE_TS_DATASETS,
    eval_temporal_kernel,
    holm_correction,
    load_dataset,
    _csr_to_torch_gpu,
)
from run_e1_closed_form import compute_causal_trend_counts
from run_v4_part2_controls_and_robustness import build_actr_log1p_sparse_custom
from v4_helpers import _metrics_from_topk20

DATASETS = [
    "MovieLens-1M",
    "KuaiRec",
    "Amazon_Toys",
    "Amazon_Beauty",
    "Amazon_Sports",
    "Foursquare-TKY",
    "Gowalla",
]
UNMASKED_PRIMARY = {"Foursquare-TKY", "Gowalla"}

# Aligned 6-Scale Grid: 5 finite log-spaced scales + None (infinity / zero decay)
TAU_GRID_6 = {
    "MovieLens-1M": [0.0004, 0.01, 0.05, 10.0, 250.0, None],
    "KuaiRec": [0.05, 2.5, 10.0, 50.0, 250.0, None],
    "Foursquare-TKY": [0.05, 2.5, 10.0, 50.0, 250.0, None],
    "Gowalla": [0.05, 2.5, 10.0, 50.0, 250.0, None],
    "Amazon_Toys": [0.5, 10.0, 50.0, 250.0, 2500.0, None],
    "Amazon_Beauty": [0.5, 10.0, 50.0, 250.0, 2500.0, None],
    "Amazon_Sports": [0.5, 10.0, 50.0, 250.0, 2500.0, None],
}

# Legacy narrow tau cutoff (strictly for Pitfall 2 quantification)
NARROW_TAU_CUTOFF = {
    "MovieLens-1M": 0.05 + 1e-9,
    "KuaiRec": 2.5 + 1e-9,
    "Foursquare-TKY": 2.5 + 1e-9,
    "Gowalla": 2.5 + 1e-9,
    "Amazon_Toys": 50.0 + 1e-9,
    "Amazon_Beauty": 50.0 + 1e-9,
    "Amazon_Sports": 50.0 + 1e-9,
}

ALL_7_KERNELS = [
    ("Constant", [None]),
    ("Pure_Exp", [None]),
    ("TALE_Clipped", [0.02, 0.10, 0.40]),
    ("Simple_PowerLaw", [0.25, 0.65, 1.50]),
    ("Stretched_Exp", [0.25, 0.55, 0.85]),
    ("Log_Decay", [0.50, 1.50, 3.00]),
    ("ML_Exact", [0.30, 0.55, 0.80]),
]

LOO_4_KERNELS = [
    ("Constant", [None]),
    ("Pure_Exp", [None]),
    ("Log_Decay", [0.50, 1.50, 3.00]),
    ("ML_Exact", [0.30, 0.55, 0.80]),
]

CUTOFF_3_KERNELS = [
    ("Constant", [None]),
    ("Pure_Exp", [None]),
    ("ML_Exact", [0.30, 0.55, 0.80]),
]

# Smooth horizon sweep grid (8 points) for Train-Only & Fig 1 mobility curves
POS_INF_CURVE_HORIZONS = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, None]
POS_INF_CURVE_LABELS = ["1", "2", "5", "10", "20", "50", "100", "inf"]

# Strictly matched 6x6 Positional-Only grid vs TAU_GRID_6 (M4 parity)
POS_TR_HORIZONS = [2.0, 5.0, 10.0, 20.0, 50.0, None]
POS_TR_LABELS = ["2", "5", "10", "20", "50", "inf"]
POS_INF_TUNE_HORIZONS = [1.0, 2.0, 5.0, 20.0, 50.0, None]
POS_INF_TUNE_LABELS = ["1", "2", "5", "20", "50", "inf"]

ACTR_D_GRID = [0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 1.00]
OUT_JSON = os.path.join(P0_RES_DIR, "v11_closed_form_results.json")


def tau_lbl(t):
    if t is None or (isinstance(t, float) and math.isinf(t)):
        return "inf"
    return f"{float(t):.6g}"


def eval_kernel_v11(dts, tau, kn, shp):
    if kn == "Constant" or tau is None or (isinstance(tau, float) and math.isinf(tau)):
        return np.ones_like(dts, dtype=np.float32)
    return eval_temporal_kernel(dts, float(tau), kn, shp).astype(np.float32)


# ============================================================================
# 1. Unified Mean-Targeted Statistical Engine + MDE / Power (M2, M9)
# ============================================================================
def paired_stats_v11(a, b, delta_abs=0.50, delta_rel_2=0.02, delta_rel_5=0.05, n_boot=5000):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = a - b
    n = int(len(d))
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    diff = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(max(n, 1)) if n > 1 else 0.0
    dz = diff / sd if sd > 1e-12 else 0.0
    rel_pct = (diff / mean_b * 100.0) if abs(mean_b) > 1e-9 else 0.0

    # 5,000-resample paired bootstrap CI (chunked for low peak RAM)
    rng = np.random.default_rng(42)
    b_res = np.empty(n_boot, dtype=np.float64)
    chunk_b = 500
    for k0 in range(0, n_boot, chunk_b):
        k1 = min(n_boot, k0 + chunk_b)
        idx = rng.integers(0, n, size=(k1 - k0, n))
        b_res[k0:k1] = d[idx].mean(axis=1)
    ci95 = [round(float(np.percentile(b_res, 2.5)), 4), round(float(np.percentile(b_res, 97.5)), 4)]
    ci90 = [round(float(np.percentile(b_res, 5.0)), 4), round(float(np.percentile(b_res, 95.0)), 4)]

    nz = np.any(np.abs(d) > 1e-12)
    if nz and n > 1:
        if se > 1e-12:
            p_ttest = float(ttest_1samp(d, popmean=0.0, alternative="two-sided").pvalue)
        else:
            p_ttest = 0.0 if abs(diff) > 1e-12 else 1.0
        try:
            p_wilc = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            p_wilc = 1.0
    else:
        p_ttest = 1.0
        p_wilc = 1.0

    df = max(n - 1, 1)
    if se > 1e-12:
        t_crit_two = float(student_t.ppf(0.975, df))
        t_crit_80 = float(student_t.ppf(0.80, df))
        t_crit_one = float(student_t.ppf(0.95, df))
        mde80_abs = (t_crit_two + t_crit_80) * se
    else:
        t_crit_one = 1.645
        mde80_abs = 0.0
    mde80_rel_pct = 100.0 * mde80_abs / max(mean_b, 1e-6)

    def _tost_block(delta):
        delta = max(float(delta), 1e-9)
        if se <= 1e-12:
            p_t = 0.0 if abs(diff) < delta else 1.0
            pwr = 1.0
        else:
            p1 = float(ttest_1samp(d, popmean=-delta, alternative="greater").pvalue)
            p2 = float(ttest_1samp(d, popmean=+delta, alternative="less").pvalue)
            p_t = max(p1, p2)
            margin = delta / se - t_crit_one
            pwr = max(0.0, float(2.0 * student_t.cdf(margin, df) - 1.0)) if margin > 0 else 0.0
        boot_in = bool((ci90[0] > -delta) and (ci90[1] < +delta))
        return {
            "delta": round(float(delta), 4),
            "p_tost": float(p_t),
            "boot90_in_bounds": boot_in,
            "equiv": bool(p_t < 0.05 and boot_in),
            "power_tost_0": round(float(pwr), 4),
        }

    abs_blk = _tost_block(delta_abs)
    rel2_blk = _tost_block(delta_rel_2 * max(mean_b, 1e-6))
    rel5_blk = _tost_block(delta_rel_5 * max(mean_b, 1e-6))

    return {
        "n": n,
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "abs_diff": round(diff, 4),
        "rel_pct": round(rel_pct, 3),
        "sd_diff": round(sd, 4),
        "se_diff": round(se, 5),
        "cohen_dz": round(dz, 4),
        "ci95": ci95,
        "ci90": ci90,
        "p_ttest": float(p_ttest),
        "p_wilcoxon": float(p_wilc),
        "mde80_abs": round(float(mde80_abs), 4),
        "mde80_rel_pct": round(float(mde80_rel_pct), 2),
        "tost_abs_05pp": abs_blk,
        "tost_rel_2pct": rel2_blk,
        "tost_rel_5pct": rel5_blk,
        # Backwards-convenient top-level aliases
        "p_tost_abs": abs_blk["p_tost"],
        "equiv_abs_05pp": abs_blk["equiv"],
        "p_tost_rel2": rel2_blk["p_tost"],
        "equiv_rel_2pct": rel2_blk["equiv"],
        "p_tost_rel5": rel5_blk["p_tost"],
        "equiv_rel_5pct": rel5_blk["equiv"],
    }


# ============================================================================
# 2. Two-Stage Temporal Split & LOO Unified Builder
# ============================================================================
def build_split_bundle_v11(sequences, split_name):
    total_trans = sum(max(0, len(s) - 1) for s in sequences)
    same_ts_cnt = sum(1 for s in sequences for a, b in zip(s, s[1:]) if a[0] == b[0])
    same_ts_pct = round(100.0 * same_ts_cnt / max(total_trans, 1), 2)

    if split_name == "LOO":
        val_seqs = [s[:-1] for s in sequences if len(s) >= 4]
        te_seqs = list(sequences)
        trained_items = set(x[1] for s in te_seqs for x in s[:-1])
        cold_cnt = sum(1 for s in te_seqs if s[-1][1] not in trained_items)
        warm_mask = np.array([s[-1][1] in trained_items for s in te_seqs], dtype=bool)
        gaps = [(s[-1][0] - s[-2][0]) / 86400.0 for s in te_seqs if len(s) >= 2]
        meta = {
            "split": "LOO",
            "t_val": None,
            "t_cut": None,
            "same_ts_pct": same_ts_pct,
            "n_val_users": len(val_seqs),
            "n_train_users": len(te_seqs),
            "n_test_users": len(te_seqs),
            "cold_target_count": int(cold_cnt),
            "cold_target_pct": round(100.0 * cold_cnt / max(len(te_seqs), 1), 2),
            "warm_target_count": int(np.sum(warm_mask)),
            "repeat_pct": round(
                100.0 * sum(1 for s in te_seqs if s[-1][1] in {x[1] for x in s[:-1]}) / max(len(te_seqs), 1),
                2,
            ),
            "median_gap_days": round(float(np.median(gaps)) if gaps else 0.0, 2),
        }
        return (
            {"train_seqs": val_seqs, "eval_seqs": val_seqs},
            {"train_seqs": te_seqs, "eval_seqs": te_seqs},
            meta,
            warm_mask,
            None,
        )

    frac = {"GTS_80": 0.80, "GTS_85": 0.85, "GTS_90": 0.90}[split_name]
    val_frac = frac - 0.10
    all_ts = np.concatenate([[x[0] for x in s] for s in sequences])
    t_val = float(np.percentile(all_ts, val_frac * 100.0))
    t_cut = float(np.percentile(all_ts, frac * 100.0))

    val_train_seqs, val_eval_seqs = [], []
    te_train_seqs, te_eval_seqs = [], []
    gts_user_indices = []

    for u_idx, s in enumerate(sequences):
        hv = [x for x in s if x[0] <= t_val]
        fv = [x for x in s if t_val < x[0] <= t_cut]
        if len(hv) >= 2:
            val_train_seqs.append(hv + [(t_val + 1.0, -1)])
            if len(fv) >= 1:
                val_eval_seqs.append(hv + [fv[0]])

        ht = [x for x in s if x[0] <= t_cut]
        ft = [x for x in s if x[0] > t_cut]
        if len(ht) >= 2:
            te_train_seqs.append(ht + [(t_cut + 1.0, -1)])
            if len(ft) >= 1:
                te_eval_seqs.append(ht + [ft[0]])
                gts_user_indices.append(u_idx)

    trained_items = set(x[1] for seq in te_train_seqs for x in seq[:-1])
    cold_cnt = sum(1 for seq in te_eval_seqs if seq[-1][1] not in trained_items)
    warm_mask = np.array([seq[-1][1] in trained_items for seq in te_eval_seqs], dtype=bool)
    gaps = [(seq[-1][0] - seq[-2][0]) / 86400.0 for seq in te_eval_seqs]
    val_trained_items = set(x[1] for seq in val_train_seqs for x in seq[:-1])
    val_cold_cnt = sum(1 for seq in val_eval_seqs if seq[-1][1] not in val_trained_items)

    meta = {
        "split": split_name,
        "t_val": t_val,
        "t_cut": t_cut,
        "same_ts_pct": same_ts_pct,
        "n_val_train_users": len(val_train_seqs),
        "n_val_users": len(val_eval_seqs),
        "val_cold_target_pct": round(100.0 * val_cold_cnt / max(len(val_eval_seqs), 1), 2),
        "n_train_users": len(te_train_seqs),
        "n_test_users": len(te_eval_seqs),
        "cold_target_count": int(cold_cnt),
        "cold_target_pct": round(100.0 * cold_cnt / max(len(te_eval_seqs), 1), 2),
        "warm_target_count": int(np.sum(warm_mask)),
        "repeat_pct": round(
            100.0 * sum(1 for seq in te_eval_seqs if seq[-1][1] in {x[1] for x in seq[:-1]}) / max(len(te_eval_seqs), 1),
            2,
        ),
        "median_gap_days": round(float(np.median(gaps)) if gaps else 0.0, 2),
    }
    return (
        {"train_seqs": val_train_seqs, "eval_seqs": val_eval_seqs},
        {"train_seqs": te_train_seqs, "eval_seqs": te_eval_seqs},
        meta,
        warm_mask,
        gts_user_indices,
    )


def prepare_bundle_arrays(bundle, window_days, max_seq_len=50):
    train_seqs = bundle["train_seqs"]
    eval_seqs = bundle["eval_seqs"]
    tc = compute_causal_trend_counts(train_seqs, window_days=window_days)

    src_rows, src_cols, src_dt, src_pos, src_cnt = [], [], [], [], []
    tgt_rows, tgt_cols, tgt_cnt = [], [], []
    idx_count = 0
    for u, seq in enumerate(train_seqs):
        tr = seq[:-1]
        cnts = tc[u]
        if max_seq_len is not None and len(tr) > max_seq_len:
            tr = tr[-max_seq_len:]
            cnts = cnts[-max_seq_len:]
        m = len(tr)
        if m < 2:
            continue
        ts = np.array([x[0] for x in tr], dtype=np.float64) / 86400.0
        its = np.array([x[1] for x in tr], dtype=np.int32)
        for j in range(m - 1):
            t_tgt = ts[j + 1]
            n_src = j + 1
            src_rows.append(np.full(n_src, idx_count, dtype=np.int32))
            src_cols.append(its[:n_src])
            src_dt.append(np.maximum(0.0, t_tgt - ts[:n_src]))
            src_pos.append(np.arange(n_src, 0, -1, dtype=np.float64))
            src_cnt.append(cnts[:n_src])
            tgt_rows.append(idx_count)
            tgt_cols.append(its[j + 1])
            tgt_cnt.append(cnts[j + 1])
            idx_count += 1

    pre = {
        "src_rows": np.concatenate(src_rows),
        "src_cols": np.concatenate(src_cols),
        "src_dt": np.concatenate(src_dt),
        "src_pos": np.concatenate(src_pos),
        "src_cnt": np.concatenate(src_cnt),
        "tgt_rows": np.asarray(tgt_rows, dtype=np.int32),
        "tgt_cols": np.asarray(tgt_cols, dtype=np.int32),
        "tgt_cnt": np.asarray(tgt_cnt, dtype=np.float64),
        "idx_count": idx_count,
    }

    n_u = len(eval_seqs)
    inf_u, inf_i, inf_pos, inf_dt, inf_dt_leaky = [], [], [], [], []
    test_target = np.zeros(n_u, dtype=np.int32)
    seen_r, seen_c, seen_sets = [], [], []
    for u, seq in enumerate(eval_seqs):
        tr = seq[:-1]
        test_target[u] = seq[-1][1]
        ss = set(x[1] for x in tr)
        seen_sets.append(ss)
        if ss:
            seen_r.extend([u] * len(ss))
            seen_c.extend(ss)
        t_tgt = seq[-1][0] / 86400.0
        if max_seq_len is not None and len(tr) > max_seq_len:
            tr = tr[-max_seq_len:]
        m = len(tr)
        ts_tr = np.array([x[0] for x in tr], dtype=np.float64) / 86400.0
        inf_u.append(np.full(m, u, dtype=np.int32))
        inf_i.append(np.array([x[1] for x in tr], dtype=np.int32))
        inf_pos.append(np.arange(m - 1, -1, -1, dtype=np.float64))
        inf_dt.append(np.maximum(0.0, ts_tr[-1] - ts_tr))
        inf_dt_leaky.append(np.maximum(0.0, t_tgt - ts_tr))

    inf_pre = {
        "n_users": n_u,
        "inf_u": np.concatenate(inf_u),
        "inf_i": np.concatenate(inf_i),
        "inf_pos": np.concatenate(inf_pos),
        "inf_dt": np.concatenate(inf_dt),
        "inf_dt_leaky": np.concatenate(inf_dt_leaky),
        "test_target": test_target,
        "seen_sets": seen_sets,
        "seen_rows": np.asarray(seen_r, dtype=np.int32),
        "seen_cols": np.asarray(seen_c, dtype=np.int32),
    }
    return pre, inf_pre


def build_seen_csr(inf_pre, num_items):
    return sp.csr_matrix(
        (np.ones(len(inf_pre["seen_rows"]), dtype=np.uint8), (inf_pre["seen_rows"], inf_pre["seen_cols"])),
        shape=(inf_pre["n_users"], num_items),
        dtype=np.uint8,
    )


def build_X_pos(inf_pre, num_items, tau_inf):
    if tau_inf is None or (isinstance(tau_inf, float) and math.isinf(tau_inf)):
        w = np.ones_like(inf_pre["inf_pos"], dtype=np.float32)
    else:
        w = np.exp(-inf_pre["inf_pos"] / max(float(tau_inf), 1e-9)).astype(np.float32)
    return sp.csr_matrix((w, (inf_pre["inf_u"], inf_pre["inf_i"])), shape=(inf_pre["n_users"], num_items), dtype=np.float32)


def build_X_rt(inf_pre, num_items, kernel_name, tau_q, k_param, leaky=False):
    dts = inf_pre["inf_dt_leaky"] if leaky else inf_pre["inf_dt"]
    w = eval_kernel_v11(dts, tau_q, kernel_name, k_param)
    return sp.csr_matrix((w, (inf_pre["inf_u"], inf_pre["inf_i"])), shape=(inf_pre["n_users"], num_items), dtype=np.float32)


# ============================================================================
# 3. 2x2 Block Schur-Complement GPU Inverse + Block cuBLAS W = P @ K
# ============================================================================
def block2x2_gpu_spd_inverse(G):
    n = G.shape[0]
    m = n // 2
    if not torch.cuda.is_available():
        return np.linalg.inv(G.astype(np.float64)).astype(np.float32)

    G11 = torch.from_numpy(np.ascontiguousarray(G[:m, :m])).to("cuda", dtype=torch.float32)
    L11 = torch.linalg.cholesky(G11)
    del G11
    G11_inv = torch.cholesky_inverse(L11)
    del L11

    G12 = torch.from_numpy(np.ascontiguousarray(G[:m, m:])).to("cuda", dtype=torch.float32)
    G22 = torch.from_numpy(np.ascontiguousarray(G[m:, m:])).to("cuda", dtype=torch.float32)
    C = G11_inv @ G12
    del G12
    S = G22 - (C.T @ (torch.from_numpy(np.ascontiguousarray(G[:m, m:])).to("cuda", dtype=torch.float32)))
    del G22
    S = 0.5 * (S + S.T)
    Ls = torch.linalg.cholesky(S)
    del S
    S_inv = torch.cholesky_inverse(Ls)
    del Ls

    C_Sinv = C @ S_inv
    P11 = G11_inv + C_Sinv @ C.T
    del G11_inv, C

    P = np.empty((n, n), dtype=np.float32)
    P[:m, :m] = P11.cpu().numpy()
    del P11
    CS_np = (-C_Sinv).cpu().numpy()
    del C_Sinv
    P[:m, m:] = CS_np
    P[m:, :m] = CS_np.T
    P[m:, m:] = S_inv.cpu().numpy()
    del S_inv, CS_np
    torch.cuda.empty_cache()
    return P


def block_cublas_W(P_np, K_sp, order="F"):
    n = P_np.shape[0]
    W_np = np.empty((n, n), dtype=np.float32, order=order)
    if not torch.cuda.is_available():
        K_d = K_sp.toarray().astype(np.float32, copy=False)
        return np.asarray(P_np @ K_d, dtype=np.float32, order=order)

    blk = 3200
    for c0 in range(0, n, blk):
        c1 = min(n, c0 + blk)
        Kb = torch.from_numpy(K_sp[:, c0:c1].toarray().astype(np.float32, copy=False)).to("cuda")
        acc = torch.zeros((n, c1 - c0), device="cuda", dtype=torch.float32)
        for r0 in range(0, n, blk):
            r1 = min(n, r0 + blk)
            Pb = torch.from_numpy(np.ascontiguousarray(P_np[:, r0:r1])).to("cuda")
            acc += Pb @ Kb[r0:r1]
            del Pb
        W_np[:, c0:c1] = acc.cpu().numpy()
        del Kb, acc
    torch.cuda.empty_cache()
    return W_np


def solve_W_matrix(pre, num_items, reg_weight, beta, w_src_raw, scb=None, w_tgt=None, gpu_direct_thresh=8500):
    if abs(beta) > 1e-12:
        scb_use = np.power(pre["src_cnt"], beta).astype(np.float32) if scb is None else scb
        w_src = (w_src_raw * scb_use).astype(np.float32, copy=False)
        wt_use = np.power(pre["tgt_cnt"], beta).astype(np.float32) if w_tgt is None else w_tgt
    else:
        w_src = w_src_raw.astype(np.float32, copy=False)
        wt_use = np.ones_like(pre["tgt_cnt"], dtype=np.float32)

    S = sp.csr_matrix((w_src, (pre["src_rows"], pre["src_cols"])), shape=(pre["idx_count"], num_items), dtype=np.float32)
    T = sp.csr_matrix((wt_use, (pre["tgt_rows"], pre["tgt_cols"])), shape=(pre["idx_count"], num_items), dtype=np.float32)
    G = (S.T @ S).toarray()
    G[np.arange(num_items), np.arange(num_items)] += np.float32(reg_weight)
    K_sp = (S.T @ T).tocsr()
    del S, T

    if torch.cuda.is_available() and num_items <= gpu_direct_thresh:
        G_t = torch.from_numpy(G).to(device="cuda", dtype=torch.float32)
        del G
        torch.linalg.cholesky(G_t, out=G_t)
        K_g = torch.from_numpy(K_sp.toarray().astype(np.float32, copy=False)).to("cuda")
        del K_sp
        W_g = torch.cholesky_solve(K_g, G_t, upper=False)
        del K_g, G_t
        return {"W_g": W_g.cpu()}  # store on CPU safely when cached, move to GPU during eval
    else:
        P_np = block2x2_gpu_spd_inverse(G)
        del G
        W_np = block_cublas_W(P_np, K_sp, order="F")
        del P_np, K_sp
        return {"W_np": W_np}


def eval_from_W(
    W_handle,
    num_items,
    X_map,
    tgt,
    seen_csr=None,
    eval_masked=False,
    eval_unmasked=False,
    X_stack_pre=None,
    keys_pre=None,
    X_batches_gpu=None,
    col_chunk=2048,
):
    keys = keys_pre if keys_pre is not None else list(X_map.keys())
    n_k = len(keys)
    n_u = tgt.shape[0]
    tgt_sub = tgt[:, None]
    out = {}
    use_cuda = torch.cuda.is_available()

    def _pack_res(tk_np):
        r10, n10, r20, n20 = _metrics_from_topk20(tk_np, tgt_sub)
        return (
            {
                "Recall@10": round(float(np.mean(r10)), 4),
                "NDCG@10": round(float(np.mean(n10)), 4),
                "Recall@20": round(float(np.mean(r20)), 4),
                "NDCG@20": round(float(np.mean(n20)), 4),
            },
            n10,
            r10,
        )

    if use_cuda and "W_g" in W_handle:
        W_g = W_handle["W_g"].to("cuda")
        X_stack = X_stack_pre if X_stack_pre is not None else sp.vstack([X_map[k] for k in keys], format="csr")
        total_rows = n_k * n_u
        tk_u_all = np.empty((total_rows, 20), dtype=np.int32) if eval_unmasked else None
        tk_m_all = np.empty((total_rows, 20), dtype=np.int32) if eval_masked else None
        b_rows = 3500
        for r0 in range(0, total_rows, b_rows):
            r1 = min(total_rows, r0 + b_rows)
            Xb_g = _csr_to_torch_gpu(X_stack[r0:r1])
            sub_g = torch.sparse.mm(Xb_g, W_g)
            del Xb_g
            if eval_unmasked:
                _, tk = torch.topk(sub_g, 20, dim=1)
                tk_u_all[r0:r1] = tk.cpu().numpy().astype(np.int32)
                del tk
            if eval_masked:
                u_idxs = np.arange(r0, r1) % n_u
                sc = seen_csr[u_idxs].tocoo()
                if sc.nnz > 0:
                    sub_g[
                        torch.from_numpy(sc.row.astype(np.int64)).to("cuda"),
                        torch.from_numpy(sc.col.astype(np.int64)).to("cuda"),
                    ] = -1e30
                _, tk = torch.topk(sub_g, 20, dim=1)
                tk_m_all[r0:r1] = tk.cpu().numpy().astype(np.int32)
                del tk
            del sub_g
        del W_g
        torch.cuda.empty_cache()
        for idx_k, k in enumerate(keys):
            s0, s1 = idx_k * n_u, (idx_k + 1) * n_u
            out[k] = {
                "masked": _pack_res(tk_m_all[s0:s1]) if eval_masked else None,
                "unmasked": _pack_res(tk_u_all[s0:s1]) if eval_unmasked else None,
            }
        return out

    W_np = W_handle["W_np"]
    total_rows = n_k * n_u
    if X_batches_gpu is None:
        X_stack = X_stack_pre if X_stack_pre is not None else sp.vstack([X_map[k] for k in keys], format="csr")
        if use_cuda:
            X_batches = [_csr_to_torch_gpu(X_stack[r0:min(total_rows, r0 + 25000)]) for r0 in range(0, total_rows, 25000)]
        else:
            X_batches = [X_stack[r0:min(total_rows, r0 + 25000)] for r0 in range(0, total_rows, 25000)]
        own_batches = True
    else:
        X_batches = X_batches_gpu
        own_batches = False

    dev = "cuda" if use_cuda else "cpu"
    bv_u = torch.full((total_rows, 20), -1e30, device=dev, dtype=torch.float32) if eval_unmasked else None
    bi_u = torch.zeros((total_rows, 20), device=dev, dtype=torch.int64) if eval_unmasked else None
    bv_m = torch.full((total_rows, 20), -1e30, device=dev, dtype=torch.float32) if eval_masked else None
    bi_m = torch.zeros((total_rows, 20), device=dev, dtype=torch.int64) if eval_masked else None

    for c0 in range(0, num_items, col_chunk):
        c1 = min(num_items, c0 + col_chunk)
        k_top = min(20, c1 - c0)
        Wc_np = np.ascontiguousarray(W_np[:, c0:c1])
        Wc_g = torch.from_numpy(Wc_np).to(dev)
        sc_col = seen_csr[:, c0:c1] if eval_masked else None

        r0 = 0
        for Xb in X_batches:
            bs = Xb.shape[0]
            r1 = r0 + bs
            sub = torch.sparse.mm(Xb, Wc_g) if use_cuda else torch.from_numpy((Xb @ Wc_np).astype(np.float32, copy=False))
            if eval_unmasked:
                vc, ic = torch.topk(sub, k_top, dim=1)
                mv = torch.cat([bv_u[r0:r1], vc], dim=1)
                mi = torch.cat([bi_u[r0:r1], ic + c0], dim=1)
                nv, pos = torch.topk(mv, 20, dim=1)
                bv_u[r0:r1] = nv
                bi_u[r0:r1] = torch.gather(mi, 1, pos)
                del vc, ic, mv, mi, nv, pos
            if eval_masked:
                u_idxs = np.arange(r0, r1) % n_u
                sc_b = sc_col[u_idxs].tocoo()
                if sc_b.nnz > 0:
                    sub[
                        torch.from_numpy(sc_b.row.astype(np.int64)).to(dev),
                        torch.from_numpy(sc_b.col.astype(np.int64)).to(dev),
                    ] = -1e30
                vc, ic = torch.topk(sub, k_top, dim=1)
                mv = torch.cat([bv_m[r0:r1], vc], dim=1)
                mi = torch.cat([bi_m[r0:r1], ic + c0], dim=1)
                nv, pos = torch.topk(mv, 20, dim=1)
                bv_m[r0:r1] = nv
                bi_m[r0:r1] = torch.gather(mi, 1, pos)
                del vc, ic, mv, mi, nv, pos
            del sub
            r0 = r1
        del Wc_g

    tk_u_all = bi_u.cpu().numpy().astype(np.int32) if eval_unmasked else None
    tk_m_all = bi_m.cpu().numpy().astype(np.int32) if eval_masked else None
    del bv_u, bi_u, bv_m, bi_m
    if own_batches:
        del X_batches
    if use_cuda:
        torch.cuda.empty_cache()

    for idx_k, k in enumerate(keys):
        s0, s1 = idx_k * n_u, (idx_k + 1) * n_u
        out[k] = {
            "masked": _pack_res(tk_m_all[s0:s1]) if eval_masked else None,
            "unmasked": _pack_res(tk_u_all[s0:s1]) if eval_unmasked else None,
        }
    return out


def fit_and_eval_v11(
    pre,
    num_items,
    reg_weight,
    beta,
    w_src_raw,
    X_map,
    tgt,
    seen_csr=None,
    eval_masked=False,
    eval_unmasked=False,
    scb=None,
    w_tgt=None,
    X_stack_pre=None,
    keys_pre=None,
    X_batches_gpu=None,
    W_handle_pre=None,
):
    W_h = W_handle_pre if W_handle_pre is not None else solve_W_matrix(
        pre, num_items, reg_weight, beta, w_src_raw, scb=scb, w_tgt=w_tgt
    )
    res = eval_from_W(
        W_h,
        num_items,
        X_map,
        tgt,
        seen_csr=seen_csr,
        eval_masked=eval_masked,
        eval_unmasked=eval_unmasked,
        X_stack_pre=X_stack_pre,
        keys_pre=keys_pre,
        X_batches_gpu=X_batches_gpu,
    )
    return res, (W_h if W_handle_pre is None else None)


# ============================================================================
# 4. Cognitive Repeat Baselines (Personal-Freq, ACT-R BLA, SLIST) + Hybrid
# ============================================================================
def eval_personal_and_actr_fast(sequences, num_items, d_grid, max_history=50):
    n_users = len(sequences)
    pop_cnt = np.zeros(num_items, dtype=np.float64)
    for seq in sequences:
        for _, it in seq[:-1]:
            pop_cnt[it] += 1.0
    pop_top20 = np.argsort(-pop_cnt)[:20].tolist()
    delta_days = 1.0 / 86400.0

    pf_r10, pf_n10, pf_r20, pf_n20 = (np.zeros(n_users) for _ in range(4))
    ac_r10 = {d: np.zeros(n_users) for d in d_grid}
    ac_n10 = {d: np.zeros(n_users) for d in d_grid}
    ac_r20 = {d: np.zeros(n_users) for d in d_grid}
    ac_n20 = {d: np.zeros(n_users) for d in d_grid}

    def _pad_and_score(top, tgt, pop_top, u, r10_arr, n10_arr, r20_arr, n20_arr):
        if len(top) < 20:
            st = set(top)
            for p_it in pop_top:
                if p_it not in st:
                    top.append(p_it)
                    st.add(p_it)
                    if len(top) >= 20:
                        break
        top20 = top[:20]
        if tgt in top20:
            rk = top20.index(tgt)
            r20_arr[u] = 100.0
            n20_arr[u] = (1.0 / math.log2(rk + 2.0)) * 100.0
            if rk < 10:
                r10_arr[u] = 100.0
                n10_arr[u] = (1.0 / math.log2(rk + 2.0)) * 100.0

    d_arr = np.asarray(d_grid, dtype=np.float64)
    for u, seq in enumerate(sequences):
        tgt = seq[-1][1]
        tr = seq[:-1]
        if max_history is not None and len(tr) > max_history:
            tr = tr[-max_history:]
        cnt, last_t = {}, {}
        t_last = tr[-1][0] / 86400.0
        uniq_items, item_to_pos = [], {}
        ts_arr = np.array([ts / 86400.0 for ts, _ in tr], dtype=np.float64)
        dt_arr = np.maximum(0.0, t_last - ts_arr) + delta_days
        for ts, it in tr:
            cnt[it] = cnt.get(it, 0) + 1
            last_t[it] = ts
            if it not in item_to_pos:
                item_to_pos[it] = len(uniq_items)
                uniq_items.append(it)
        top_pf = sorted(cnt.keys(), key=lambda it: (cnt[it], last_t[it], pop_cnt[it]), reverse=True)[:20]
        _pad_and_score(top_pf, tgt, pop_top20, u, pf_r10, pf_n10, pf_r20, pf_n20)

        m_uniq = len(uniq_items)
        acts = np.zeros((len(d_grid), m_uniq), dtype=np.float64)
        pow_mat = dt_arr[None, :] ** (-d_arr[:, None])
        for idx_k, (_, it) in enumerate(tr):
            acts[:, item_to_pos[it]] += pow_mat[:, idx_k]
        pops_u = pop_cnt[uniq_items]
        for id_d, dv in enumerate(d_grid):
            row_a = acts[id_d]
            top_ac = [uniq_items[k] for k in sorted(range(m_uniq), key=lambda k: (row_a[k], pops_u[k]), reverse=True)[:20]]
            _pad_and_score(top_ac, tgt, pop_top20, u, ac_r10[dv], ac_n10[dv], ac_r20[dv], ac_n20[dv])

    pf_sum = {
        "Recall@10": round(float(np.mean(pf_r10)), 4),
        "NDCG@10": round(float(np.mean(pf_n10)), 4),
        "Recall@20": round(float(np.mean(pf_r20)), 4),
        "NDCG@20": round(float(np.mean(pf_n20)), 4),
    }
    ac_sums = {
        dv: {
            "Recall@10": round(float(np.mean(ac_r10[dv])), 4),
            "NDCG@10": round(float(np.mean(ac_n10[dv])), 4),
            "Recall@20": round(float(np.mean(ac_r20[dv])), 4),
            "NDCG@20": round(float(np.mean(ac_n20[dv])), 4),
        }
        for dv in d_grid
    }
    return pf_sum, pf_n10, ac_sums, ac_n10


def eval_tale_plus_actr_v11(
    pre_val, inf_val, pre_te, inf_te, val_eval_seqs, te_eval_seqs,
    n_i, reg, beta, w_tr_val, X_inf_val, w_tr_te, X_inf_te,
    d_grid, eval_unm, max_seq_len=50
):
    t0 = time.time()
    if not eval_unm:
        zero_m = {"Recall@10": 0.0, "NDCG@10": 0.0, "Recall@20": 0.0, "NDCG@20": 0.0}
        z_v = np.zeros(inf_te["n_users"], dtype=np.float64)
        return zero_m, {"best_d": 0.05, "val_NDCG@10": 0.0, **zero_m, "d_curve_test": {}}, z_v, z_v, None, None, 0.0

    _, _, val_ac_sums, _ = eval_personal_and_actr_fast(val_eval_seqs, n_i, d_grid, max_history=max_seq_len)
    best_d = max(d_grid, key=lambda d: val_ac_sums[d]["NDCG@10"])
    pf_sum, pf_n10, te_ac_sums, te_ac_n10 = eval_personal_and_actr_fast(te_eval_seqs, n_i, d_grid, max_history=max_seq_len)

    actr_curve = {str(d): {"Recall@10": te_ac_sums[d]["Recall@10"], "NDCG@10": te_ac_sums[d]["NDCG@10"]} for d in d_grid}
    res_ac = {
        "best_d": best_d,
        "val_NDCG@10": val_ac_sums[best_d]["NDCG@10"],
        **te_ac_sums[best_d],
        "d_curve_test": actr_curve,
    }
    ac_n10 = te_ac_n10[best_d]

    gammas = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
    X_ac_val = build_actr_log1p_sparse_custom(val_eval_seqs, n_i, d_actr=best_d, max_history=max_seq_len)
    X_ac_te = build_actr_log1p_sparse_custom(te_eval_seqs, n_i, d_actr=best_d, max_history=max_seq_len)

    def _fit_W_safe(pre_s, w_raw):
        if abs(beta) > 1e-12:
            ws = (w_raw * np.power(pre_s["src_cnt"], beta)).astype(np.float32)
            wt = np.power(pre_s["tgt_cnt"], beta).astype(np.float32)
        else:
            ws = w_raw.astype(np.float32)
            wt = np.ones_like(pre_s["tgt_cnt"], dtype=np.float32)
        S = sp.csr_matrix((ws, (pre_s["src_rows"], pre_s["src_cols"])), shape=(pre_s["idx_count"], n_i), dtype=np.float32)
        T = sp.csr_matrix((wt, (pre_s["tgt_rows"], pre_s["tgt_cols"])), shape=(pre_s["idx_count"], n_i), dtype=np.float32)
        G = (S.T @ S).toarray()
        G[np.arange(n_i), np.arange(n_i)] += np.float32(reg)
        K_sp = (S.T @ T).tocsr()
        del S, T
        P_np = block2x2_gpu_spd_inverse(G)
        del G
        W_np = block_cublas_W(P_np, K_sp, order="C")
        del P_np, K_sp
        return W_np

    def _eval_blend_safe(W_np, X_t_sp, X_a_sp, inf_s, gam_list):
        n_u = inf_s["n_users"]
        tgt_sub = inf_s["test_target"][:, None]
        scores_out = {g: np.zeros((n_u, 20), dtype=np.int32) for g in gam_list}
        b_u = 1500
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        for u0 in range(0, n_u, b_u):
            u1 = min(n_u, u0 + b_u)
            st_np = (X_t_sp[u0:u1] @ W_np).astype(np.float32, copy=False)
            sa_np = X_a_sp[u0:u1].toarray().astype(np.float32, copy=False)
            st_g = torch.from_numpy(st_np).to(dev)
            sa_g = torch.from_numpy(sa_np).to(dev)
            del st_np, sa_np
            mt = st_g.mean(dim=1, keepdim=True)
            sdt = st_g.std(dim=1, unbiased=False, keepdim=True).clamp(min=1e-6)
            zt = (st_g - mt) / sdt
            ma = sa_g.mean(dim=1, keepdim=True)
            sda = sa_g.std(dim=1, unbiased=False, keepdim=True).clamp(min=1e-6)
            za = (sa_g - ma) / sda
            del st_g, sa_g
            for g in gam_list:
                _, tk = torch.topk(zt + g * za, 20, dim=1)
                scores_out[g][u0:u1] = tk.cpu().numpy().astype(np.int32)
                del tk
            del zt, za
        out_m = {}
        for g in gam_list:
            r10, n10, r20, n20 = _metrics_from_topk20(scores_out[g], tgt_sub)
            out_m[g] = (
                {
                    "Recall@10": round(float(np.mean(r10)), 4),
                    "NDCG@10": round(float(np.mean(n10)), 4),
                    "Recall@20": round(float(np.mean(r20)), 4),
                    "NDCG@20": round(float(np.mean(n20)), 4),
                },
                n10,
            )
        return out_m

    W_v = _fit_W_safe(pre_val, w_tr_val)
    v_blend = _eval_blend_safe(W_v, X_inf_val, X_ac_val, inf_val, gammas)
    del W_v
    best_gam = max(gammas, key=lambda g: v_blend[g][0]["NDCG@10"])

    W_t = _fit_W_safe(pre_te, w_tr_te)
    t_blend = _eval_blend_safe(W_t, X_inf_te, X_ac_te, inf_te, [best_gam])
    del W_t
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    hyb_out = {
        "best_gamma": best_gam,
        "best_d": best_d,
        "val_NDCG@10": v_blend[best_gam][0]["NDCG@10"],
        **t_blend[best_gam][0],
    }
    return pf_sum, res_ac, pf_n10, ac_n10, hyb_out, t_blend[best_gam][1], round(time.time() - t0, 2)


def run_slist_v11(train_seqs, eval_seqs, n_i, reg_weight, tau_pos=4.0, alpha_mix=0.7, eval_unm=False, max_seq_len=50):
    t0 = time.time()
    n_tr = len(train_seqs)
    u_r, u_c, u_w, sr, sc, sw, tr_r, tr_c = [], [], [], [], [], [], [], []
    idx_cnt = 0
    for u, seq in enumerate(train_seqs):
        tr = seq[:-1]
        if len(tr) > max_seq_len:
            tr = tr[-max_seq_len:]
        m = len(tr)
        if m < 2:
            continue
        its = np.array([x[1] for x in tr], dtype=np.int32)
        pos_rev = np.arange(m - 1, -1, -1, dtype=np.float64)
        u_r.append(np.full(m, u, dtype=np.int32))
        u_c.append(its)
        u_w.append(np.exp(-pos_rev / max(tau_pos, 1e-6)).astype(np.float32))
        st_j = max(0, m - 16)
        for j in range(st_j, m - 1):
            n_src = j + 1
            d_src = np.arange(j, -1, -1, dtype=np.float64)
            sr.append(np.full(n_src, idx_cnt, dtype=np.int32))
            sc.append(its[:n_src])
            sw.append(np.exp(-d_src / max(tau_pos, 1e-6)).astype(np.float32))
            tr_r.append(idx_cnt)
            tr_c.append(its[j + 1])
            idx_cnt += 1

    X_sl = sp.csr_matrix((np.concatenate(u_w), (np.concatenate(u_r), np.concatenate(u_c))), shape=(n_tr, n_i), dtype=np.float32)
    S_t = sp.csr_matrix((np.concatenate(sw), (np.concatenate(sr), np.concatenate(sc))), shape=(idx_cnt, n_i), dtype=np.float32)
    T_t = sp.csr_matrix((np.ones(len(tr_r), dtype=np.float32), (tr_r, tr_c)), shape=(idx_cnt, n_i), dtype=np.float32)
    G_sl = (alpha_mix * (S_t.T @ S_t).toarray() + (1.0 - alpha_mix) * (X_sl.T @ X_sl).toarray()).astype(np.float32)
    G_sl[np.arange(n_i), np.arange(n_i)] += np.float32(reg_weight)
    C_sp = (S_t.T @ T_t).tocsr()
    del X_sl, S_t, T_t

    P_sl = block2x2_gpu_spd_inverse(G_sl)
    del G_sl
    B2 = block_cublas_W(P_sl, C_sp, order="C")
    del C_sp
    diagP = np.maximum(np.diag(P_sl), 1e-8)
    B1 = -P_sl / diagP[None, :]
    np.fill_diagonal(B1, 0.0)
    B_sl = (alpha_mix * B2 + (1.0 - alpha_mix) * B1).astype(np.float32)
    del P_sl, B1, B2

    n_ev = len(eval_seqs)
    ev_r, ev_c, ev_w, seen_r, seen_c = [], [], [], [], []
    tgts = np.zeros(n_ev, dtype=np.int32)
    for u, seq in enumerate(eval_seqs):
        tr = seq[:-1]
        tgts[u] = seq[-1][1]
        ss = set(x[1] for x in tr)
        if ss:
            seen_r.extend([u] * len(ss))
            seen_c.extend(ss)
        if len(tr) > max_seq_len:
            tr = tr[-max_seq_len:]
        m = len(tr)
        its = np.array([x[1] for x in tr], dtype=np.int32)
        pos_rev = np.arange(m - 1, -1, -1, dtype=np.float64)
        ev_r.append(np.full(m, u, dtype=np.int32))
        ev_c.append(its)
        ev_w.append(np.exp(-pos_rev / max(tau_pos, 1e-6)).astype(np.float32))
    X_ev = sp.csr_matrix((np.concatenate(ev_w), (np.concatenate(ev_r), np.concatenate(ev_c))), shape=(n_ev, n_i), dtype=np.float32)
    seen_csr = None if eval_unm else sp.csr_matrix((np.ones(len(seen_r), dtype=np.uint8), (seen_r, seen_c)), shape=(n_ev, n_i), dtype=np.uint8)

    tk_all = np.empty((n_ev, 20), dtype=np.int32)
    B_g = torch.from_numpy(B_sl).to("cuda") if (torch.cuda.is_available() and n_i <= 8500) else None
    b_u = 2500
    for u0 in range(0, n_ev, b_u):
        u1 = min(n_ev, u0 + b_u)
        if B_g is not None:
            Xb = _csr_to_torch_gpu(X_ev[u0:u1])
            sub = torch.sparse.mm(Xb, B_g)
            del Xb
        else:
            sub_np = (X_ev[u0:u1] @ B_sl).astype(np.float32, copy=False)
            sub = torch.from_numpy(sub_np).to("cuda" if torch.cuda.is_available() else "cpu")
            del sub_np
        if not eval_unm:
            sc_b = seen_csr[u0:u1].tocoo()
            if sc_b.nnz > 0:
                sub[
                    torch.from_numpy(sc_b.row.astype(np.int64)).to(sub.device),
                    torch.from_numpy(sc_b.col.astype(np.int64)).to(sub.device),
                ] = -1e30
        _, tk = torch.topk(sub, 20, dim=1)
        tk_all[u0:u1] = tk.cpu().numpy().astype(np.int32)
        del sub, tk
    del B_sl, B_g
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    r10, n10, r20, n20 = _metrics_from_topk20(tk_all, tgts[:, None])
    return (
        {
            "time_sec": round(time.time() - t0, 2),
            "Recall@10": round(float(np.mean(r10)), 4),
            "NDCG@10": round(float(np.mean(n10)), 4),
            "Recall@20": round(float(np.mean(r20)), 4),
            "NDCG@20": round(float(np.mean(n20)), 4),
        },
        n10,
        r10,
    )


# ============================================================================
# 5. Exact 4-Step Additive LOO -> GTS_90 Decomposition (M1)
# ============================================================================
def run_loo_to_gts90_decomposition(
    ds_name, seqs, n_i, base_cfg, gts_meta, warm_mask, gts_user_indices,
    gts_tr_res, gts_bo_res, loo_vecs_tr, loo_vecs_bo, gts_vecs_tr, gts_vecs_bo,
    pre_te_gts, inf_te_gts, seen_te_gts, scb_gts, wt_gts, X_pos_te_gts
):
    reg = float(base_cfg["reg_weight"])
    beta = float(base_cfg["beta"])
    win_days = float(base_cfg["window_days"])
    eval_unm = ds_name in UNMASKED_PRIMARY
    eval_msk = not eval_unm
    prim_key = "unmasked" if eval_unm else "masked"
    t_cut = gts_meta["t_cut"]

    # Cross-user future leakage training corpus:
    # Other users keep full LOO training prefixes (s[:-1], including > t_cut);
    # GTS_90 test users keep strictly causal hist (<= t_cut) with zero self-target leakage!
    gts_set = set(gts_user_indices)
    xleak_train_seqs = []
    for u_idx, s in enumerate(seqs):
        if u_idx in gts_set:
            ht = [x for x in s if x[0] <= t_cut]
            if len(ht) >= 2:
                xleak_train_seqs.append(ht + [(t_cut + 1.0, -1)])
        else:
            if len(s) >= 3:
                xleak_train_seqs.append(s)

    # Eval bundle matches GTS_90 test targets (ht + [ft[0]])
    gts_eval_seqs = []
    for u_idx in gts_user_indices:
        s = seqs[u_idx]
        ht = [x for x in s if x[0] <= t_cut]
        ft = [x for x in s if x[0] > t_cut]
        gts_eval_seqs.append(ht + [ft[0]])

    pre_xl, inf_xl = prepare_bundle_arrays(
        {"train_seqs": xleak_train_seqs, "eval_seqs": gts_eval_seqs}, win_days, max_seq_len=50
    )
    scb_xl = np.power(pre_xl["src_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None
    wt_xl = np.power(pre_xl["tgt_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None

    decomp = {}
    for kn in ("Pure_Exp", "ML_Exact"):
        decomp[kn] = {}
        # Train-Only uses GTS_90 config for Steps 2,3,4
        for reg_name, cfg_src, vec_loo, vec_gts in (
            ("Train-Only", gts_tr_res[kn], loo_vecs_tr[kn], gts_vecs_tr[kn]),
            ("Both", gts_bo_res[kn], loo_vecs_bo[kn], gts_vecs_bo[kn]),
        ):
            t_tr = cfg_src["tau_train"]
            shp = cfg_src["shape"]
            w_xl = eval_kernel_v11(pre_xl["src_dt"], t_tr, kn, shp)
            if reg_name == "Train-Only":
                X_q = {"q": X_pos_te_gts[f"pos|{cfg_src['tau_inf']}"]}
            else:
                X_q = {"q": build_X_rt(inf_te_gts, n_i, kn, cfg_src["tau_q"], shp)}
            r_xl, _ = fit_and_eval_v11(
                pre_xl, n_i, reg, beta, w_xl, X_q, inf_xl["test_target"],
                seen_csr=seen_te_gts, eval_masked=eval_msk, eval_unmasked=eval_unm,
                scb=scb_xl, w_tgt=wt_xl,
            )
            _, vec_xl, _ = r_xl["q"][prim_key]

            s0 = float(np.mean(vec_loo))
            s1 = float(np.mean(vec_loo[gts_user_indices]))
            s2 = float(np.mean(vec_xl[warm_mask]))
            s3 = float(np.mean(vec_gts[warm_mask]))
            s4 = float(np.mean(vec_gts))

            d_cohort = s1 - s0
            d_gap = s2 - s1
            d_leak = s3 - s2
            d_cold = s4 - s3
            assert abs((s0 + d_cohort + d_gap + d_leak + d_cold) - s4) < 1e-4

            decomp[kn][reg_name] = {
                "step0_loo_all": round(s0, 4),
                "step1_loo_cohort": round(s1, 4),
                "step2_crossleak_gts90_warm": round(s2, 4),
                "step3_causal_gts90_warm": round(s3, 4),
                "step4_causal_gts90_all": round(s4, 4),
                "delta_cohort": round(d_cohort, 4),
                "delta_target_gap": round(d_gap, 4),
                "delta_future_leak": round(d_leak, 4),
                "delta_cold_turnover": round(d_cold, 4),
                "total_drop_pp": round(s4 - s0, 4),
                "total_ratio_loo_over_gts": round(s0 / max(s4, 1e-6), 2),
            }
    del pre_xl, inf_xl
    return decomp


# ============================================================================
# 6. Main Dataset x Split Runner
# ============================================================================
def run_split_for_dataset(ds_name, split_name, seqs, n_i, base_cfg, loo_cache=None):
    t_split0 = time.time()
    is_full = (split_name == "GTS_90")
    is_loo = (split_name == "LOO")
    kernel_specs = ALL_7_KERNELS if is_full else (LOO_4_KERNELS if is_loo else CUTOFF_3_KERNELS)
    eval_unm = ds_name in UNMASKED_PRIMARY
    eval_msk = not eval_unm
    prim_key = "unmasked" if eval_unm else "masked"

    reg = float(base_cfg["reg_weight"])
    beta = float(base_cfg["beta"])
    win_days = float(base_cfg["window_days"])
    tau_grid = TAU_GRID_6[ds_name]
    narrow_cut = NARROW_TAU_CUTOFF[ds_name]

    val_b, te_b, meta, warm_mask, gts_user_indices = build_split_bundle_v11(seqs, split_name)
    pre_val, inf_val = prepare_bundle_arrays(val_b, win_days, max_seq_len=50)
    pre_te, inf_te = prepare_bundle_arrays(te_b, win_days, max_seq_len=50)
    seen_val_csr = build_seen_csr(inf_val, n_i) if (eval_msk or ((is_full or is_loo) and eval_unm)) else None
    seen_te_csr = build_seen_csr(inf_te, n_i) if eval_msk else None

    scb_val = np.power(pre_val["src_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None
    wt_val = np.power(pre_val["tgt_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None
    scb_te = np.power(pre_te["src_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None
    wt_te = np.power(pre_te["tgt_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None

    X_pos_val = {f"pos|{l}": build_X_pos(inf_val, n_i, ti) for l, ti in zip(POS_INF_CURVE_LABELS, POS_INF_CURVE_HORIZONS)}
    X_pos_te = {f"pos|{l}": build_X_pos(inf_te, n_i, ti) for l, ti in zip(POS_INF_CURVE_LABELS, POS_INF_CURVE_HORIZONS)}

    train_only_res, both_res, inf_only_res, pitfall2_narrow = {}, {}, {}, {}
    both_finite_res = {}
    leakage_retuned = {} if is_full else None
    test_vecs_tr, test_vecs_both, test_vecs_inf = {}, {}, {}
    test_r10_tr, test_r10_both = {}, {}

    use_batch_cache = (n_i > 8500 and torch.cuda.is_available())
    # Cache W matrix for tau_tr = None (flat weights = 1.0) across all 7 kernels!
    W_const_val_cache = None
    W_const_te_cache = None

    # ------------------------------------------------------------------
    # (A) Loop over Kernels (Train-Only, Both, FiniteCap, Pitfalls 1-2, Leak)
    # ------------------------------------------------------------------
    for kn, shape_list in kernel_specs:
        t_kn = time.time()
        best_tr_v, best_tr_cfg = -1.0, None
        best_bo_v, best_bo_cfg = -1.0, None
        best_bo_fin_v, best_bo_fin_cfg = -1.0, None
        best_narrow_tr_v, best_narrow_tr_cfg = -1.0, None
        best_narrow_bo_v, best_narrow_bo_cfg = -1.0, None
        best_mask_tr_v, best_mask_tr_cfg = -1.0, None
        best_lk_v, best_lk_cfg = -1.0, None

        do_pitfall1 = (is_full or is_loo) and eval_unm and kn in ("Constant", "Pure_Exp", "ML_Exact")
        do_leak = is_full and kn in ("Pure_Exp", "ML_Exact")
        taus_to_eval = [None] if kn == "Constant" else tau_grid

        for shp in shape_list:
            if kn == "Constant":
                X_rt_val = {"rt|inf": build_X_rt(inf_val, n_i, "Constant", None, None)}
            else:
                X_rt_val = {f"rt|{tau_lbl(tq)}": build_X_rt(inf_val, n_i, kn, tq, shp) for tq in tau_grid}
            X_lk_val = {f"lk|{tau_lbl(tq)}": build_X_rt(inf_val, n_i, kn, tq, shp, leaky=True) for tq in tau_grid} if do_leak else {}
            X_all_val = {**X_pos_val, **X_rt_val, **X_lk_val}
            keys_val = list(X_all_val.keys())
            X_stack_val = sp.vstack([X_all_val[k] for k in keys_val], format="csr")
            X_batches_gpu = (
                [_csr_to_torch_gpu(X_stack_val[r0:min(X_stack_val.shape[0], r0 + 25000)]) for r0 in range(0, X_stack_val.shape[0], 25000)]
                if use_batch_cache else None
            )

            for t_tr in taus_to_eval:
                is_flat = (kn == "Constant" or t_tr is None)
                w_v = eval_kernel_v11(pre_val["src_dt"], t_tr, kn, shp)
                vr, w_new = fit_and_eval_v11(
                    pre_val, n_i, reg, beta, w_v, X_all_val, inf_val["test_target"],
                    seen_csr=seen_val_csr,
                    eval_masked=(eval_msk or do_pitfall1),
                    eval_unmasked=eval_unm,
                    scb=scb_val, w_tgt=wt_val,
                    X_stack_pre=X_stack_val, keys_pre=keys_val, X_batches_gpu=X_batches_gpu,
                    W_handle_pre=(W_const_val_cache if is_flat else None),
                )
                if is_flat and W_const_val_cache is None:
                    W_const_val_cache = w_new

                is_narrow_tr = (kn == "Constant") or (t_tr is not None and t_tr <= narrow_cut)

                for pl in POS_INF_CURVE_LABELS:
                    v_sc = vr[f"pos|{pl}"][prim_key][0]["NDCG@10"]
                    if v_sc > best_tr_v:
                        best_tr_v, best_tr_cfg = v_sc, (t_tr, shp, pl)
                    if kn == "Pure_Exp" and is_narrow_tr and v_sc > best_narrow_tr_v:
                        best_narrow_tr_v, best_narrow_tr_cfg = v_sc, (t_tr, shp, pl)
                    if do_pitfall1:
                        vm_sc = vr[f"pos|{pl}"]["masked"][0]["NDCG@10"]
                        if vm_sc > best_mask_tr_v:
                            best_mask_tr_v, best_mask_tr_cfg = vm_sc, (t_tr, shp, pl)

                for qk in X_rt_val.keys():
                    tq_str = qk.split("|")[1]
                    tq_val = None if tq_str == "inf" else float(tq_str)
                    v_sc = vr[qk][prim_key][0]["NDCG@10"]
                    if v_sc > best_bo_v:
                        best_bo_v, best_bo_cfg = v_sc, (t_tr, shp, tq_val, qk)
                    if (t_tr is not None) and (tq_val is not None) and v_sc > best_bo_fin_v:
                        best_bo_fin_v, best_bo_fin_cfg = v_sc, (t_tr, shp, tq_val, qk)
                    if kn == "Pure_Exp" and is_narrow_tr and (tq_val is not None and tq_val <= narrow_cut) and v_sc > best_narrow_bo_v:
                        best_narrow_bo_v, best_narrow_bo_cfg = v_sc, (t_tr, shp, tq_val, qk)

                if do_leak:
                    for lk_k in X_lk_val.keys():
                        tq_lstr = lk_k.split("|")[1]
                        tq_lval = None if tq_lstr == "inf" else float(tq_lstr)
                        v_sc = vr[lk_k][prim_key][0]["NDCG@10"]
                        if v_sc > best_lk_v:
                            best_lk_v = v_sc
                            best_lk_cfg = (t_tr, shp, tq_lval, lk_k)

            del X_rt_val, X_lk_val, X_all_val, X_stack_val, X_batches_gpu
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        te_jobs = {}
        def _add_te_job(t_tr, shp, role, qk, X_sp):
            te_jobs.setdefault((t_tr, shp), []).append((role, qk, X_sp))

        _add_te_job(best_tr_cfg[0], best_tr_cfg[1], "tr", f"pos|{best_tr_cfg[2]}", X_pos_te[f"pos|{best_tr_cfg[2]}"])
        _add_te_job(best_bo_cfg[0], best_bo_cfg[1], "bo", best_bo_cfg[3], build_X_rt(inf_te, n_i, kn, best_bo_cfg[2], best_bo_cfg[1]))
        if kn in ("Pure_Exp", "ML_Exact") and is_full and best_bo_fin_cfg is not None:
            _add_te_job(best_bo_fin_cfg[0], best_bo_fin_cfg[1], "bo_fin", best_bo_fin_cfg[3], build_X_rt(inf_te, n_i, kn, best_bo_fin_cfg[2], best_bo_fin_cfg[1]))
        if kn == "Pure_Exp":
            _add_te_job(best_narrow_tr_cfg[0], None, "nar_tr", f"pos|{best_narrow_tr_cfg[2]}", X_pos_te[f"pos|{best_narrow_tr_cfg[2]}"])
            _add_te_job(best_narrow_bo_cfg[0], None, "nar_bo", best_narrow_bo_cfg[3], build_X_rt(inf_te, n_i, "Pure_Exp", best_narrow_bo_cfg[2], None))
        if do_pitfall1:
            _add_te_job(best_mask_tr_cfg[0], best_mask_tr_cfg[1], "p1_tr", f"pos|{best_mask_tr_cfg[2]}", X_pos_te[f"pos|{best_mask_tr_cfg[2]}"])
        if do_leak:
            _add_te_job(best_lk_cfg[0], best_lk_cfg[1], "lk", best_lk_cfg[3], build_X_rt(inf_te, n_i, kn, best_lk_cfg[2], best_lk_cfg[1], leaky=True))

        role_out = {}
        for (t_tr, shp), items in te_jobs.items():
            is_flat = (kn == "Constant" or t_tr is None)
            X_sub = {f"{role}::{qk}": xsp for role, qk, xsp in items}
            w_t = eval_kernel_v11(pre_te["src_dt"], t_tr, kn, shp)
            tr_res, w_new = fit_and_eval_v11(
                pre_te, n_i, reg, beta, w_t, X_sub, inf_te["test_target"],
                seen_csr=seen_te_csr, eval_masked=eval_msk, eval_unmasked=eval_unm,
                scb=scb_te, w_tgt=wt_te,
                W_handle_pre=(W_const_te_cache if is_flat else None),
            )
            if is_flat and W_const_te_cache is None:
                W_const_te_cache = w_new
            for role, qk, _ in items:
                role_out[role] = tr_res[f"{role}::{qk}"][prim_key]

        tr_sum, tr_vec, tr_r10 = role_out["tr"]
        bo_sum, bo_vec, bo_r10 = role_out["bo"]
        test_vecs_tr[kn] = tr_vec
        test_vecs_both[kn] = bo_vec
        test_r10_tr[kn] = tr_r10
        test_r10_both[kn] = bo_r10

        train_only_res[kn] = {
            "tau_train": best_tr_cfg[0], "shape": best_tr_cfg[1], "tau_inf": best_tr_cfg[2],
            "val_NDCG@10": round(best_tr_v, 4), "time_sec": round(time.time() - t_kn, 2), **tr_sum,
        }
        both_res[kn] = {
            "tau_train": best_bo_cfg[0], "shape": best_bo_cfg[1], "tau_q": best_bo_cfg[2],
            "val_NDCG@10": round(best_bo_v, 4), **bo_sum,
        }
        if "bo_fin" in role_out:
            bf_s, bf_v, _ = role_out["bo_fin"]
            both_finite_res[kn] = {
                "tau_train": best_bo_fin_cfg[0], "shape": best_bo_fin_cfg[1], "tau_q": best_bo_fin_cfg[2],
                "val_NDCG@10": round(best_bo_fin_v, 4), **bf_s,
            }
            test_vecs_both[f"{kn}_FiniteCap"] = bf_v
        if kn == "Pure_Exp":
            n_tr_s, n_tr_v, _ = role_out["nar_tr"]
            n_bo_s, n_bo_v, _ = role_out["nar_bo"]
            pitfall2_narrow["narrow_Pure_Exp_TrainOnly"] = {
                "tau_train": best_narrow_tr_cfg[0], "tau_inf": best_narrow_tr_cfg[2], "val_NDCG@10": round(best_narrow_tr_v, 4), **n_tr_s
            }
            pitfall2_narrow["narrow_Pure_Exp_Both"] = {
                "tau_train": best_narrow_bo_cfg[0], "tau_q": best_narrow_bo_cfg[2], "val_NDCG@10": round(best_narrow_bo_v, 4), **n_bo_s
            }
            test_vecs_tr["Narrow_Pure_Exp"] = n_tr_v
            test_vecs_both["Narrow_Pure_Exp"] = n_bo_v
        if do_pitfall1:
            p1_s, p1_v, _ = role_out["p1_tr"]
            pitfall2_narrow[f"pitfall1_masked_tauinf_{kn}"] = {
                "masked_val_tau_train": best_mask_tr_cfg[0],
                "masked_val_shape": best_mask_tr_cfg[1],
                "masked_val_tau_inf": best_mask_tr_cfg[2],
                "unmasked_test": p1_s,
            }
            test_vecs_tr[f"P1_MaskTauInf_{kn}"] = p1_v
        if do_leak:
            lk_s, lk_v, _ = role_out["lk"]
            st_lk = paired_stats_v11(lk_v, bo_vec)
            leakage_retuned[kn] = {
                "NoLeak_cfg": {"tau_train": best_bo_cfg[0], "shape": best_bo_cfg[1], "tau_q": best_bo_cfg[2]},
                "Leaky_cfg": {"tau_train": best_lk_cfg[0], "shape": best_lk_cfg[1], "tau_q": best_lk_cfg[2], "val_NDCG@10": round(best_lk_v, 4)},
                "NoLeak_test": bo_sum,
                "Leaky_test": lk_s,
                "Leaky_minus_NoLeak": st_lk,
            }

        print(
            f"  [{ds_name:14s} | {split_name:6s}] {kn:15s} | "
            f"Tr={tr_sum['NDCG@10']:6.3f} (t={tau_lbl(best_tr_cfg[0])},s={best_tr_cfg[1]},ti={best_tr_cfg[2]}) | "
            f"Bo={bo_sum['NDCG@10']:6.3f} (t={tau_lbl(best_bo_cfg[0])},q={tau_lbl(best_bo_cfg[2])}) | {time.time()-t_kn:.1f}s",
            flush=True,
        )

    del W_const_val_cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # (B) Aligned 6x6 Positional-Only, FiniteCap Control & Inference-Only
    # ------------------------------------------------------------------
    pos_only_res, pos_only_fin_res, horizon_curve = {}, {}, {}
    inf_kernels = [("Pure_Exp", [None]), ("TALE_Clipped", [0.02, 0.10, 0.40]), ("Log_Decay", [0.50, 1.50, 3.00]), ("ML_Exact", [0.30, 0.55, 0.80])] if (is_full or is_loo) else []

    X_inf_val_rt = {}
    for ikn, ishps in inf_kernels:
        for ishp in ishps:
            for tq in tau_grid:
                X_inf_val_rt[f"inf|{ikn}|{ishp}|{tau_lbl(tq)}"] = build_X_rt(inf_val, n_i, ikn, tq, ishp)
    X_pos_tune_val = {f"pos|{l}": X_pos_val[f"pos|{l}"] for l in POS_INF_TUNE_LABELS}
    X_pos_loop_val = {**X_pos_tune_val, **X_inf_val_rt}
    keys_p_val = list(X_pos_loop_val.keys())
    X_stack_p_val = sp.vstack([X_pos_loop_val[k] for k in keys_p_val], format="csr")
    X_p_batches_gpu = (
        [_csr_to_torch_gpu(X_stack_p_val[r0:min(X_stack_p_val.shape[0], r0 + 25000)]) for r0 in range(0, X_stack_p_val.shape[0], 25000)]
        if use_batch_cache else None
    )

    best_po_v, best_po_cfg = -1.0, None
    best_pofin_v, best_pofin_cfg = -1.0, None
    inf_best = {ikn: (-1.0, None) for ikn, _ in inf_kernels}

    for p_tr_lbl, p_tr_val in zip(POS_TR_LABELS, POS_TR_HORIZONS):
        w_p_val = np.ones_like(pre_val["src_pos"], dtype=np.float32) if p_tr_val is None else np.exp(-pre_val["src_pos"] / float(p_tr_val)).astype(np.float32)
        vr_p, _ = fit_and_eval_v11(
            pre_val, n_i, reg, beta, w_p_val, X_pos_loop_val, inf_val["test_target"],
            seen_csr=seen_val_csr, eval_masked=eval_msk, eval_unmasked=eval_unm,
            scb=scb_val, w_tgt=wt_val, X_stack_pre=X_stack_p_val, keys_pre=keys_p_val, X_batches_gpu=X_p_batches_gpu,
        )
        for pl in POS_INF_TUNE_LABELS:
            v_sc = vr_p[f"pos|{pl}"][prim_key][0]["NDCG@10"]
            if v_sc > best_po_v:
                best_po_v, best_po_cfg = v_sc, (p_tr_lbl, pl)
            if (p_tr_lbl != "inf") and (pl != "inf") and v_sc > best_pofin_v:
                best_pofin_v, best_pofin_cfg = v_sc, (p_tr_lbl, pl)
        for ikn, ishps in inf_kernels:
            for ishp in ishps:
                for tq in tau_grid:
                    v_sc = vr_p[f"inf|{ikn}|{ishp}|{tau_lbl(tq)}"][prim_key][0]["NDCG@10"]
                    if v_sc > inf_best[ikn][0]:
                        inf_best[ikn] = (v_sc, (p_tr_lbl, ishp, tq))
    del X_inf_val_rt, X_pos_loop_val, X_stack_p_val, X_p_batches_gpu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    po_te_jobs = {}
    po_te_jobs.setdefault(best_po_cfg[0], []).append(("PosOnly", f"pos|{best_po_cfg[1]}", X_pos_te[f"pos|{best_po_cfg[1]}"]))
    if is_full and best_pofin_cfg is not None:
        po_te_jobs.setdefault(best_pofin_cfg[0], []).append(("PosFin", f"pos|{best_pofin_cfg[1]}", X_pos_te[f"pos|{best_pofin_cfg[1]}"]))
    for ikn, (_, cfg) in inf_best.items():
        ptr_l, ishp, tq = cfg
        po_te_jobs.setdefault(ptr_l, []).append((f"InfOnly|{ikn}", f"{ikn}|{ishp}|{tau_lbl(tq)}", build_X_rt(inf_te, n_i, ikn, tq, ishp)))

    for ptr_l, items in po_te_jobs.items():
        p_val = None if ptr_l == "inf" else float(ptr_l)
        w_p_te = np.ones_like(pre_te["src_pos"], dtype=np.float32) if p_val is None else np.exp(-pre_te["src_pos"] / p_val).astype(np.float32)
        X_sub = {f"{role}::{qk}": xsp for role, qk, xsp in items}
        tr_p, _ = fit_and_eval_v11(
            pre_te, n_i, reg, beta, w_p_te, X_sub, inf_te["test_target"],
            seen_csr=seen_te_csr, eval_masked=eval_msk, eval_unmasked=eval_unm, scb=scb_te, w_tgt=wt_te,
        )
        for role, qk, _ in items:
            s_m, v_n, _ = tr_p[f"{role}::{qk}"][prim_key]
            if role == "PosOnly":
                pos_only_res = {"tau_pos_tr": best_po_cfg[0], "tau_pos_inf": best_po_cfg[1], "val_NDCG@10": round(best_po_v, 4), **s_m}
                test_vecs_tr["Positional_Only"] = v_n
            elif role == "PosFin":
                pos_only_fin_res = {"tau_pos_tr": best_pofin_cfg[0], "tau_pos_inf": best_pofin_cfg[1], "val_NDCG@10": round(best_pofin_v, 4), **s_m}
                test_vecs_tr["Positional_Only_FiniteCap"] = v_n
            else:
                ikn = role.split("|")[1]
                _, cfg = inf_best[ikn]
                inf_only_res[ikn] = {"tau_pos_tr": cfg[0], "shape": cfg[1], "tau_q": cfg[2], "val_NDCG@10": round(inf_best[ikn][0], 4), **s_m}
                test_vecs_inf[ikn] = v_n

    if is_full and eval_unm:
        for kn_c in ("Constant", "Pure_Exp", "ML_Exact", "Log_Decay"):
            t_tr_c = train_only_res[kn_c]["tau_train"]
            shp_c = train_only_res[kn_c]["shape"]
            w_c_te = eval_kernel_v11(pre_te["src_dt"], t_tr_c, kn_c, shp_c)
            res_hc, _ = fit_and_eval_v11(
                pre_te, n_i, reg, beta, w_c_te, X_pos_te, inf_te["test_target"],
                seen_csr=None, eval_masked=False, eval_unmasked=True, scb=scb_te, w_tgt=wt_te,
                W_handle_pre=(W_const_te_cache if (kn_c == "Constant" or t_tr_c is None) else None),
            )
            horizon_curve[kn_c] = {pl: res_hc[f"pos|{pl}"]["unmasked"][0]["NDCG@10"] for pl in POS_INF_CURVE_LABELS}

    del W_const_te_cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # (C) Cognitive Repeat Baselines, SLIST, & TALE + ACT-R Hybrid
    # ------------------------------------------------------------------
    slist_res = None
    if is_full or is_loo:
        slist_sum, slist_vec, _ = run_slist_v11(te_b["train_seqs"], te_b["eval_seqs"], n_i, reg_weight=reg, eval_unm=eval_unm, max_seq_len=50)
        slist_res = slist_sum
        test_vecs_tr["SLIST"] = slist_vec

    if eval_unm:
        bo_ml = both_res["ML_Exact"]
        w_te_best = eval_kernel_v11(pre_te["src_dt"], bo_ml["tau_train"], "ML_Exact", bo_ml["shape"])
        X_te_best = build_X_rt(inf_te, n_i, "ML_Exact", bo_ml["tau_q"], bo_ml["shape"])
        w_val_best = eval_kernel_v11(pre_val["src_dt"], bo_ml["tau_train"], "ML_Exact", bo_ml["shape"])
        X_val_best = build_X_rt(inf_val, n_i, "ML_Exact", bo_ml["tau_q"], bo_ml["shape"])
    else:
        w_val_best, X_val_best, w_te_best, X_te_best = None, None, None, None

    pf_res, actr_res, pf_n10, ac_n10, hyb_res, hyb_n10, _ = eval_tale_plus_actr_v11(
        pre_val, inf_val, pre_te, inf_te, val_b["eval_seqs"], te_b["eval_seqs"],
        n_i, reg, beta, w_val_best, X_val_best, w_te_best, X_te_best,
        ACTR_D_GRID, eval_unm=eval_unm, max_seq_len=50,
    )
    if eval_unm:
        test_vecs_tr["Personal_Freq"] = pf_n10
        test_vecs_tr["ACT_R"] = ac_n10
        test_vecs_both["TALE_ML_plus_ACTR"] = hyb_n10

    # ------------------------------------------------------------------
    # (D) Formal TOST, MDE/Power & Pitfall Comparisons (Full & Warm Subset)
    # ------------------------------------------------------------------
    stats_out = {"train_only": {}, "both": {}, "pitfall1": {}, "pitfall2": {}, "horizon_and_repeat": {}}
    for kn, _ in kernel_specs:
        if kn == "Pure_Exp":
            continue
        stats_out["train_only"][f"{kn}_vs_Pure_Exp"] = paired_stats_v11(test_vecs_tr[kn], test_vecs_tr["Pure_Exp"])
        stats_out["both"][f"{kn}_vs_Pure_Exp"] = paired_stats_v11(test_vecs_both[kn], test_vecs_both["Pure_Exp"])
    if "Log_Decay" in test_vecs_tr:
        stats_out["train_only"]["ML_Exact_vs_Log_Decay"] = paired_stats_v11(test_vecs_tr["ML_Exact"], test_vecs_tr["Log_Decay"])
        stats_out["both"]["ML_Exact_vs_Log_Decay"] = paired_stats_v11(test_vecs_both["ML_Exact"], test_vecs_both["Log_Decay"])
    stats_out["train_only"]["ML_Exact_vs_Constant"] = paired_stats_v11(test_vecs_tr["ML_Exact"], test_vecs_tr["Constant"])
    stats_out["both"]["ML_Exact_vs_Constant"] = paired_stats_v11(test_vecs_both["ML_Exact"], test_vecs_both["Constant"])

    stats_out["horizon_and_repeat"]["PositionalOnly_vs_Both_ML_Exact"] = paired_stats_v11(test_vecs_tr["Positional_Only"], test_vecs_both["ML_Exact"])
    stats_out["horizon_and_repeat"]["PositionalOnly_vs_Both_Pure_Exp"] = paired_stats_v11(test_vecs_tr["Positional_Only"], test_vecs_both["Pure_Exp"])
    stats_out["horizon_and_repeat"]["Constant_vs_Both_ML_Exact"] = paired_stats_v11(test_vecs_tr["Constant"], test_vecs_both["ML_Exact"])
    stats_out["horizon_and_repeat"]["Constant_vs_Both_Pure_Exp"] = paired_stats_v11(test_vecs_tr["Constant"], test_vecs_both["Pure_Exp"])
    if is_full:
        stats_out["horizon_and_repeat"]["PosOnly_FinCap_vs_Both_ML_FinCap"] = paired_stats_v11(
            test_vecs_tr["Positional_Only_FiniteCap"], test_vecs_both["ML_Exact_FiniteCap"]
        )
        stats_out["horizon_and_repeat"]["PosOnly_FinCap_vs_Both_Exp_FinCap"] = paired_stats_v11(
            test_vecs_tr["Positional_Only_FiniteCap"], test_vecs_both["Pure_Exp_FiniteCap"]
        )
    if eval_unm:
        stats_out["horizon_and_repeat"]["Hybrid_vs_ACT_R"] = paired_stats_v11(test_vecs_both["TALE_ML_plus_ACTR"], test_vecs_tr["ACT_R"])
        stats_out["horizon_and_repeat"]["Hybrid_vs_Both_ML_Exact"] = paired_stats_v11(test_vecs_both["TALE_ML_plus_ACTR"], test_vecs_both["ML_Exact"])
        stats_out["horizon_and_repeat"]["Hybrid_vs_Personal_Freq"] = paired_stats_v11(test_vecs_both["TALE_ML_plus_ACTR"], test_vecs_tr["Personal_Freq"])

    stats_out["pitfall2"]["ML_minus_NarrowExp_TrainOnly"] = paired_stats_v11(test_vecs_tr["ML_Exact"], test_vecs_tr["Narrow_Pure_Exp"])
    stats_out["pitfall2"]["ML_minus_WideExp_TrainOnly"] = stats_out["train_only"]["ML_Exact_vs_Pure_Exp"]
    stats_out["pitfall2"]["ML_minus_NarrowExp_Both"] = paired_stats_v11(test_vecs_both["ML_Exact"], test_vecs_both["Narrow_Pure_Exp"])
    stats_out["pitfall2"]["ML_minus_WideExp_Both"] = stats_out["both"]["ML_Exact_vs_Pure_Exp"]
    stats_out["pitfall2"]["WideExp_minus_NarrowExp_TrainOnly"] = paired_stats_v11(test_vecs_tr["Pure_Exp"], test_vecs_tr["Narrow_Pure_Exp"])

    if (is_full or is_loo) and eval_unm:
        stats_out["pitfall1"]["ML_minus_Exp_under_MaskTauInf"] = paired_stats_v11(
            test_vecs_tr["P1_MaskTauInf_ML_Exact"], test_vecs_tr["P1_MaskTauInf_Pure_Exp"]
        )
        stats_out["pitfall1"]["ML_minus_Const_under_MaskTauInf"] = paired_stats_v11(
            test_vecs_tr["P1_MaskTauInf_ML_Exact"], test_vecs_tr["P1_MaskTauInf_Constant"]
        )
        stats_out["pitfall1"]["UnmTauInf_minus_MaskTauInf_PureExp"] = paired_stats_v11(
            test_vecs_tr["Pure_Exp"], test_vecs_tr["P1_MaskTauInf_Pure_Exp"]
        )
        stats_out["pitfall1"]["UnmTauInf_minus_MaskTauInf_Const"] = paired_stats_v11(
            test_vecs_tr["Constant"], test_vecs_tr["P1_MaskTauInf_Constant"]
        )

    # Warm-Target Subset Summaries + TOST on GTS_90 (M1)
    warm_block = None
    if is_full:
        wm = warm_mask
        w_tr, w_bo = {}, {}
        for kn, _ in kernel_specs:
            w_tr[kn] = {"NDCG@10": round(float(np.mean(test_vecs_tr[kn][wm])), 4), "Recall@10": round(float(np.mean(test_r10_tr[kn][wm])), 4)}
            w_bo[kn] = {"NDCG@10": round(float(np.mean(test_vecs_both[kn][wm])), 4), "Recall@10": round(float(np.mean(test_r10_both[kn][wm])), 4)}
        w_stats = {"train_only": {}, "both": {}}
        for kn, _ in kernel_specs:
            if kn == "Pure_Exp":
                continue
            w_stats["train_only"][f"{kn}_vs_Pure_Exp"] = paired_stats_v11(test_vecs_tr[kn][wm], test_vecs_tr["Pure_Exp"][wm])
            w_stats["both"][f"{kn}_vs_Pure_Exp"] = paired_stats_v11(test_vecs_both[kn][wm], test_vecs_both["Pure_Exp"][wm])
        warm_block = {"n_warm": int(np.sum(wm)), "train_only": w_tr, "both": w_bo, "stats": w_stats}

    # Exact 4-Step LOO -> GTS_90 Decomposition (if loo_cache provided)
    loo_decomp = None
    if is_full and loo_cache is not None:
        loo_decomp = run_loo_to_gts90_decomposition(
            ds_name, seqs, n_i, base_cfg, meta, warm_mask, gts_user_indices,
            train_only_res, both_res,
            loo_cache["tr"], loo_cache["bo"], test_vecs_tr, test_vecs_both,
            pre_te, inf_te, seen_te_csr, scb_te, wt_te, X_pos_te
        )

    # ------------------------------------------------------------------
    # (E) Quadrature Q24 vs Exact Spline Audit under Leakage-Free GTS_90
    # ------------------------------------------------------------------
    quad_audit = None
    if is_full and ds_name in FINE_TS_DATASETS:
        tr_ml = train_only_res["ML_Exact"]
        w_q_tr = eval_kernel_v11(pre_te["src_dt"], tr_ml["tau_train"], "ML_Quad24_Old", tr_ml["shape"])
        r_q_tr, _ = fit_and_eval_v11(
            pre_te, n_i, reg, beta, w_q_tr, {f"pos|{tr_ml['tau_inf']}": X_pos_te[f"pos|{tr_ml['tau_inf']}"]},
            inf_te["test_target"], seen_csr=seen_te_csr, eval_masked=eval_msk, eval_unmasked=eval_unm,
            scb=scb_te, w_tgt=wt_te,
        )
        _, q_tr_vec, _ = r_q_tr[f"pos|{tr_ml['tau_inf']}"][prim_key]

        bo_ml = both_res["ML_Exact"]
        w_q_bo = eval_kernel_v11(pre_te["src_dt"], bo_ml["tau_train"], "ML_Quad24_Old", bo_ml["shape"])
        X_q_bo = {"bo": build_X_rt(inf_te, n_i, "ML_Quad24_Old", bo_ml["tau_q"], bo_ml["shape"], leaky=False)}
        r_q_bo, _ = fit_and_eval_v11(
            pre_te, n_i, reg, beta, w_q_bo, X_q_bo,
            inf_te["test_target"], seen_csr=seen_te_csr, eval_masked=eval_msk, eval_unmasked=eval_unm,
            scb=scb_te, w_tgt=wt_te,
        )
        _, q_bo_vec, _ = r_q_bo["bo"][prim_key]
        x_den = 1.0 if bo_ml["tau_train"] is None else float(bo_ml["tau_train"])
        quad_audit = {
            "TrainOnly_Exact_vs_Q24": paired_stats_v11(test_vecs_tr["ML_Exact"], q_tr_vec),
            "Both_NoLeak_Exact_vs_Q24": paired_stats_v11(test_vecs_both["ML_Exact"], q_bo_vec),
            "x_gt_1e3_pct_train": 0.0 if bo_ml["tau_train"] is None else round(float(np.mean(pre_te["src_dt"] / x_den > 1000.0) * 100.0), 2),
        }

    out_split = {
        "meta": {**meta, "primary_mode": prim_key, "elapsed_sec": round(time.time() - t_split0, 2)},
        "train_only": train_only_res,
        "both": both_res,
        "both_finite_cap": both_finite_res if is_full else None,
        "positional_only": pos_only_res,
        "positional_only_finite_cap": pos_only_fin_res if is_full else None,
        "inference_only": inf_only_res if inf_only_res else None,
        "horizon_curve_unmasked": horizon_curve if horizon_curve else None,
        "repeat_and_slist": {
            "SLIST": slist_res,
            "Personal_Freq": pf_res,
            "ACT_R": actr_res,
            "TALE_ML_plus_ACTR": hyb_res,
        },
        "pitfall2_narrow_baseline": pitfall2_narrow,
        "warm_target_subset": warm_block,
        "loo_to_gts90_decomposition": loo_decomp,
        "stats": stats_out,
        "leakage_retuned_audit": leakage_retuned,
        "quad_noleak_audit": quad_audit,
    }
    vecs_for_loo = {"tr": test_vecs_tr, "bo": test_vecs_both} if is_loo else None
    return out_split, vecs_for_loo


# ============================================================================
# 7. Explicit Holm-Bonferroni Families F1-F3 (M9)
# ============================================================================
def apply_holm_families_v11(results):
    for split_name in ("GTS_80", "GTS_85", "GTS_90", "LOO"):
        blk = results.get("splits", {}).get(split_name, {})
        if len(blk) < 2:
            continue

        # Family F1_main_m7: 7 datasets per regime & kernel contrast (ttest + archival wilcoxon)
        for cmp_name in ("ML_Exact_vs_Pure_Exp", "Log_Decay_vs_Pure_Exp", "TALE_Clipped_vs_Pure_Exp", "ML_Exact_vs_Constant"):
            for reg_k in ("train_only", "both"):
                pt_map, pw_map = {}, {}
                for ds_name, ds_res in blk.items():
                    st = ds_res.get("stats", {}).get(reg_k, {}).get(cmp_name)
                    if st is not None:
                        pt_map[ds_name] = st["p_ttest"]
                        pw_map[ds_name] = st["p_wilcoxon"]
                if pt_map:
                    ph_t = holm_correction(pt_map)
                    ph_w = holm_correction(pw_map)
                    for ds_name in pt_map:
                        blk[ds_name]["stats"][reg_k][cmp_name]["p_ttest_holm7"] = float(ph_t[ds_name])
                        blk[ds_name]["stats"][reg_k][cmp_name]["p_wilcoxon_holm7"] = float(ph_w[ds_name])

        # Family F2_horizon_m7: 7 datasets per horizon contrast
        for cmp_h in ("PositionalOnly_vs_Both_ML_Exact", "PositionalOnly_vs_Both_Pure_Exp", "Constant_vs_Both_ML_Exact", "PosOnly_FinCap_vs_Both_ML_FinCap"):
            pt_map = {}
            for ds_name, ds_res in blk.items():
                st = ds_res.get("stats", {}).get("horizon_and_repeat", {}).get(cmp_h)
                if st is not None:
                    pt_map[ds_name] = st["p_ttest"]
            if pt_map:
                ph_t = holm_correction(pt_map)
                for ds_name in pt_map:
                    blk[ds_name]["stats"]["horizon_and_repeat"][cmp_h]["p_ttest_holm7"] = float(ph_t[ds_name])

        # Family F3_pitfall2_m7 & F3_leak_m7 on GTS_90
        if split_name == "GTS_90":
            # Warm subset F1_warm_m7
            for reg_k in ("train_only", "both"):
                pw_t = {}
                for ds_name, ds_res in blk.items():
                    ws = (ds_res.get("warm_target_subset") or {}).get("stats", {}).get(reg_k, {}).get("ML_Exact_vs_Pure_Exp")
                    if ws is not None:
                        pw_t[ds_name] = ws["p_ttest"]
                if pw_t:
                    ph = holm_correction(pw_t)
                    for ds_name in pw_t:
                        blk[ds_name]["warm_target_subset"]["stats"][reg_k]["ML_Exact_vs_Pure_Exp"]["p_ttest_holm7"] = float(ph[ds_name])

            # F3 Pitfall 2
            for p2k in ("ML_minus_NarrowExp_TrainOnly", "ML_minus_NarrowExp_Both", "WideExp_minus_NarrowExp_TrainOnly"):
                p2_map = {}
                for ds_name, ds_res in blk.items():
                    st = ds_res.get("stats", {}).get("pitfall2", {}).get(p2k)
                    if st is not None:
                        p2_map[ds_name] = st["p_ttest"]
                if p2_map:
                    ph = holm_correction(p2_map)
                    for ds_name in p2_map:
                        blk[ds_name]["stats"]["pitfall2"][p2k]["p_ttest_holm7"] = float(ph[ds_name])

            # F3 Leakage
            for lkn in ("Pure_Exp", "ML_Exact"):
                lk_map = {}
                for ds_name, ds_res in blk.items():
                    st = (ds_res.get("leakage_retuned_audit") or {}).get(lkn, {}).get("Leaky_minus_NoLeak")
                    if st is not None:
                        lk_map[ds_name] = st["p_ttest"]
                if lk_map:
                    ph = holm_correction(lk_map)
                    for ds_name in lk_map:
                        blk[ds_name]["leakage_retuned_audit"][lkn]["Leaky_minus_NoLeak"]["p_ttest_holm7"] = float(ph[ds_name])

            # Family F1_all5_m35 (5 non-exponential kernels vs Pure_Exp across 7 datasets per regime = 35 tests)
            for reg_k in ("train_only", "both"):
                p35_map = {}
                for ds_name, ds_res in blk.items():
                    for kn_c in ("TALE_Clipped", "Simple_PowerLaw", "Stretched_Exp", "Log_Decay", "ML_Exact"):
                        st = ds_res.get("stats", {}).get(reg_k, {}).get(f"{kn_c}_vs_Pure_Exp")
                        if st is not None:
                            p35_map[f"{ds_name}::{kn_c}"] = st["p_ttest"]
                if p35_map:
                    ph35 = holm_correction(p35_map)
                    for key_c, val in ph35.items():
                        ds_name, kn_c = key_c.split("::")
                        blk[ds_name]["stats"][reg_k][f"{kn_c}_vs_Pure_Exp"]["p_ttest_holm35"] = float(val)


def main():
    parser = argparse.ArgumentParser()
    # Run LOO BEFORE GTS_90 when both are requested so LOO predictions are cached for exact Step0->Step4 decomposition
    parser.add_argument("--splits", nargs="+", default=["LOO", "GTS_90", "GTS_85", "GTS_80"])
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--overwrite", action="store_true", default=False)
    args = parser.parse_args()

    t_all = time.time()
    ra_8k = json.load(open(os.path.join(P0_RES_DIR, "route_a_tale_8kernels_results.json"), encoding="utf-8"))

    out = {"protocol": "V11_temporal_val_aligned_inf_grid", "splits": {}, "tau_grids_6": TAU_GRID_6, "total_elapsed_sec": 0.0}
    if (not args.overwrite) and os.path.exists(OUT_JSON):
        try:
            out = json.load(open(OUT_JSON, encoding="utf-8"))
        except Exception:
            pass
    out.setdefault("splits", {})
    out["tau_grids_6"] = TAU_GRID_6

    def _save():
        out["total_elapsed_sec"] = round(time.time() - t_all, 2)
        apply_holm_families_v11(out)
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)

    ordered_splits = list(args.splits)
    if "GTS_90" in ordered_splits and "LOO" in ordered_splits:
        if ordered_splits.index("LOO") > ordered_splits.index("GTS_90"):
            ordered_splits.remove("LOO")
            ordered_splits.insert(ordered_splits.index("GTS_90"), "LOO")

    for ds_name in args.datasets:
        seqs, n_u, n_i = load_dataset(ds_name)
        base_cfg = ra_8k[ds_name]["base_tale_cfg"]
        print("\n" + "=" * 84)
        print(f"V11 CLOSED-FORM: {ds_name} (Users={n_u:,}, Items={n_i:,}, primary={'Unmasked' if ds_name in UNMASKED_PRIMARY else 'Masked'})")
        print("=" * 84, flush=True)
        loo_cache = None
        for sp_name in ordered_splits:
            out["splits"].setdefault(sp_name, {})
            if (not args.overwrite) and ds_name in out["splits"][sp_name]:
                # Only skip if decomposition already present when running GTS_90
                if sp_name != "LOO" and not (sp_name == "GTS_90" and out["splits"][sp_name][ds_name].get("loo_to_gts90_decomposition") is None):
                    print(f"  [Skip] {ds_name} | {sp_name} already completed", flush=True)
                    continue
            res_ds_sp, vecs_l = run_split_for_dataset(ds_name, sp_name, seqs, n_i, base_cfg, loo_cache=loo_cache)
            if vecs_l is not None:
                loo_cache = vecs_l
            out["splits"][sp_name][ds_name] = res_ds_sp
            _save()
            gc.collect()

    print(f"\nALL V11 CLOSED-FORM EXPERIMENTS COMPLETE in {time.time() - t_all:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
