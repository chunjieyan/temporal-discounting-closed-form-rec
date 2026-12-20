"""
V11 Temporal-Validated Multi-Seed Neural & Flashback Suite (GTS_90, L_max = 50)
================================================================================
Addresses M6 & M5e without modifying any V3..V10 outputs:

  1. Strict Two-Stage Temporal Validation (M6):
     - Stage 1 (Tuning): train strictly on t <= T_80 (non-overlapping stride=50);
       evaluate on first post-T_80 event in (T_80, T_90] (primary mode: Unmasked on
       mobility, Masked on standard benchmarks).
     - Two-phase multi-seed tuning: sweep all 6 configs (lr in {5e-4, 1e-3, 2e-3} x d_model in {64, 128})
       on seed 42, then confirm the top-2 configs on seed 102, selecting (d_model*, lr*) by
       2-seed mean temporal-val NDCG@10 and setting ep* = clamp(round(mean_best_epoch), 10, args.max_epochs).
     - Stage 2 (Test): retrain winning (d_model*, lr*) across 3 seeds (42, 102, 202) on
       all prefixes t <= T_90 for ep* epochs, then evaluate ONCE on first > T_90 event
       (reporting Full GTS_90 Masked/Unmasked AND Warm-Target subset metrics + timings).
     - Logs full training specifications: n_layers=2, n_heads=2, dropout, weight_decay=1e-4,
       optimizer=AdamW, grad_clip=5.0, batch_size, early-stopping patience/min_epochs.

  2. GTS_90 3-Seed GPU Flashback Ablations (--part flashback, M5e):
     - Evaluates Flashback_TimeOnly, Flashback_NoCosine, Flashback (Full) on
       Foursquare-TKY & Gowalla strictly under GTS_90 (L_max = 50, temporal val
       T_80 -> T_90, 3-seed test > T_90).

Outputs:
  - p0_experiments/results/v11_neural_results.json
  - p0_experiments/results/v11_flashback_results.json
"""

import argparse
import gc
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from core import P0_RES_DIR, load_dataset
from run_e1_neural_gpu import UnifiedSeqRecModel, chunked_full_ce_loss
from run_v3_part2_neural_mobility import FlashbackModel, load_or_build_item_coords

DATASETS = [
    "KuaiRec",
    "Foursquare-TKY",
    "MovieLens-1M",
    "Amazon_Toys",
    "Amazon_Beauty",
    "Gowalla",
    "Amazon_Sports",
]
MODELS = ["SASRec", "TiSASRec", "TiM4Rec", "FuXi-gamma"]
LR_GRID = [5e-4, 1e-3, 2e-3]
D_GRID = [64, 128]
TUNE_SEEDS = [42, 102]
TEST_SEEDS = [42, 102, 202]
UNMASKED_PRIMARY = {"Foursquare-TKY", "Gowalla"}

OUT_NEURAL_JSON = os.path.join(P0_RES_DIR, "v11_neural_results.json")
OUT_FLASH_JSON = os.path.join(P0_RES_DIR, "v11_flashback_results.json")


def _build_windows_and_eval(sequences, num_items, t_train_end, t_eval_end=None, max_len=50, min_eval_len=2):
    """
    Builds non-overlapping stride=max_len training windows from sequences truncated to <= t_train_end,
    and evaluation queries predicting first event in (t_train_end, t_eval_end] (or > t_train_end if t_eval_end is None).
    Returns dict with tensors, targets (1-indexed), seen_sets, raw_days (for Flashback), user_ids, and trained_items.
    """
    pos_gaps = []
    train_prefixes = []
    eval_records = []
    trained_items = set()

    for u_idx, s in enumerate(sequences):
        hist = [x for x in s if x[0] <= t_train_end]
        if t_eval_end is None:
            fut = [x for x in s if x[0] > t_train_end]
        else:
            fut = [x for x in s if t_train_end < x[0] <= t_eval_end]

        if len(hist) >= 2:
            train_prefixes.append((u_idx, hist))
            for _, it in hist:
                trained_items.add(it)
            ts_h = np.array([x[0] for x in hist], dtype=np.float64) / 86400.0
            d = np.diff(ts_h)
            d = d[d > 0]
            if len(d) > 0:
                pos_gaps.append(d)
        if len(hist) >= min_eval_len and len(fut) >= 1:
            eval_records.append((u_idx, hist, fut[0]))

    all_g = np.concatenate(pos_gaps) if pos_gaps else np.array([1.0])
    tau_med = max(float(np.median(all_g)), 1e-5)
    stride = max_len

    def pack_w(its_1, ts_d):
        L = len(its_1)
        arr_i = np.zeros(max_len, dtype=np.int64)
        arr_t = np.zeros(max_len, dtype=np.float32)
        arr_dt = np.zeros(max_len, dtype=np.float32)
        arr_days = np.zeros(max_len, dtype=np.float32)
        arr_i[max_len - L :] = its_1
        rel_days = ts_d - ts_d[0]
        arr_days[max_len - L :] = np.clip(rel_days, 0.0, 1e6).astype(np.float32)
        arr_t[max_len - L :] = np.clip(rel_days / tau_med, 0.0, 1e6).astype(np.float32)
        if L > 1:
            dts = np.maximum(0.0, np.diff(ts_d)) / tau_med
            arr_dt[max_len - L + 1 :] = np.log1p(dts).astype(np.float32)
        return arr_i, arr_t, arr_dt, arr_days

    tr_in, tr_tgt, tr_ts, tr_dt, tr_days, tr_u = [], [], [], [], [], []
    for u_idx, hist in train_prefixes:
        ts_h = np.array([x[0] for x in hist], dtype=np.float64) / 86400.0
        its_h = np.array([x[1] for x in hist], dtype=np.int64) + 1
        m = len(its_h)
        if m <= max_len + 1:
            win_starts = [0]
        else:
            win_starts = list(range(0, m - max_len - 1, stride)) + [m - max_len - 1]
        for st in win_starts:
            sub_i = its_h[st : st + max_len + 1]
            sub_t = ts_h[st : st + max_len + 1]
            in_i, tg_i, in_t = sub_i[:-1], sub_i[1:], sub_t[:-1]
            L = len(in_i)
            ai, at, adt, adays = pack_w(in_i, in_t)
            atg = np.zeros(max_len, dtype=np.int64)
            atg[max_len - L :] = tg_i
            tr_in.append(ai)
            tr_tgt.append(atg)
            tr_ts.append(at)
            tr_dt.append(adt)
            tr_days.append(adays)
            tr_u.append(u_idx)

    n_ev = len(eval_records)
    ev_in = np.zeros((n_ev, max_len), dtype=np.int64)
    ev_ts = np.zeros((n_ev, max_len), dtype=np.float32)
    ev_dt = np.zeros((n_ev, max_len), dtype=np.float32)
    ev_days = np.zeros((n_ev, max_len), dtype=np.float32)
    ev_tgt = np.zeros(n_ev, dtype=np.int64)
    ev_u = np.zeros(n_ev, dtype=np.int64)
    ev_seen = []
    warm_mask = np.zeros(n_ev, dtype=bool)

    for idx_e, (u_idx, hist, fut0) in enumerate(eval_records):
        ts_h = np.array([x[0] for x in hist], dtype=np.float64) / 86400.0
        its_h = np.array([x[1] for x in hist], dtype=np.int64) + 1
        ev_tgt[idx_e] = int(fut0[1]) + 1
        warm_mask[idx_e] = (fut0[1] in trained_items)
        ev_u[idx_e] = u_idx
        ev_seen.append(set(its_h.tolist()))
        ai, at, adt, adays = pack_w(its_h[-max_len:], ts_h[-max_len:])
        ev_in[idx_e], ev_ts[idx_e], ev_dt[idx_e], ev_days[idx_e] = ai, at, adt, adays

    return {
        "n_train_users": len(train_prefixes),
        "n_eval": n_ev,
        "tau_med": tau_med,
        "tr_in": torch.from_numpy(np.stack(tr_in)),
        "tr_tgt": torch.from_numpy(np.stack(tr_tgt)),
        "tr_ts": torch.from_numpy(np.stack(tr_ts)),
        "tr_dt": torch.from_numpy(np.stack(tr_dt)),
        "tr_days": torch.from_numpy(np.stack(tr_days)),
        "tr_u": torch.tensor(tr_u, dtype=torch.long),
        "ev_in": torch.from_numpy(ev_in),
        "ev_ts": torch.from_numpy(ev_ts),
        "ev_dt": torch.from_numpy(ev_dt),
        "ev_days": torch.from_numpy(ev_days),
        "ev_u": torch.from_numpy(ev_u),
        "ev_tgt": ev_tgt,
        "ev_seen": ev_seen,
        "warm_mask": warm_mask,
    }


def _pack_eval_masks(seen_sets, n_ev, batch_size=512):
    masks = []
    for u0 in range(0, n_ev, batch_size):
        u1 = min(n_ev, u0 + batch_size)
        mr, mc = [], []
        for idx_b, u in enumerate(range(u0, u1)):
            ss = seen_sets[u]
            if ss:
                mr.extend([idx_b] * len(ss))
                mc.extend([it - 1 for it in ss])
        masks.append(
            (torch.tensor(mr, dtype=torch.long), torch.tensor(mc, dtype=torch.long))
            if mr else None
        )
    return masks


class TemporalValSeqDatasetPack:
    def __init__(self, sequences, num_items, train_frac=0.90, max_len=50):
        self.num_items = num_items
        self.max_len = max_len
        all_ts = np.concatenate([[x[0] for x in s] for s in sequences])
        self.t_val = float(np.percentile(all_ts, (train_frac - 0.10) * 100.0))
        self.t_cut = float(np.percentile(all_ts, train_frac * 100.0))

        self.val_stage = _build_windows_and_eval(sequences, num_items, self.t_val, t_eval_end=self.t_cut, max_len=max_len)
        self.te_stage = _build_windows_and_eval(sequences, num_items, self.t_cut, t_eval_end=None, max_len=max_len)
        self.val_masks = _pack_eval_masks(self.val_stage["ev_seen"], self.val_stage["n_eval"], batch_size=512)
        self.te_masks = _pack_eval_masks(self.te_stage["ev_seen"], self.te_stage["n_eval"], batch_size=512)


@torch.no_grad()
def evaluate_fast(model, in_t, ts_t, dt_t, targets, mask_batches, device, batch_size=512, mask_seen=True, u_t=None, is_flashback=False, days_t=None):
    model.eval()
    n_users = len(targets)
    W = model.item_weight()
    rec10_u = np.zeros(n_users, dtype=np.float64)
    ndcg10_u = np.zeros(n_users, dtype=np.float64)
    rec20_u = np.zeros(n_users, dtype=np.float64)
    ndcg20_u = np.zeros(n_users, dtype=np.float64)
    use_amp = (device == "cuda")

    for b_idx, u0 in enumerate(range(0, n_users, batch_size)):
        u1 = min(n_users, u0 + batch_size)
        sb = in_t[u0:u1].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            if is_flashback:
                db = days_t[u0:u1].to(device, non_blocking=True)
                ub = u_t[u0:u1].to(device, non_blocking=True)
                h = model.encode(sb, db, ub)[:, -1, :]
            else:
                tsb = ts_t[u0:u1].to(device, non_blocking=True)
                dtb = dt_t[u0:u1].to(device, non_blocking=True)
                h = model.encode(sb, tsb, dtb)[:, -1, :]
            scores_g = torch.matmul(h, W.T).float()

        if mask_seen and mask_batches[b_idx] is not None:
            mr, mc = mask_batches[b_idx]
            scores_g[mr.to(device, non_blocking=True), mc.to(device, non_blocking=True)] = -1e9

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


def chunked_full_ce_backward(h_valid, tgt_valid, item_emb_weight, num_items, chunk_tokens=1024, use_amp=True):
    """
    Exact full-catalog Cross-Entropy forward+backward with bounded peak VRAM.
    Backward is executed per chunk so large FP32 logits/softmax buffers are freed
    immediately after each chunk instead of accumulating across all chunks.
    """
    n_tok = int(h_valid.shape[0])
    if n_tok == 0:
        return 0.0
    grad_h = torch.empty_like(h_valid)
    inv_n = 1.0 / float(n_tok)
    total_loss = 0.0
    dev_type = "cuda" if h_valid.is_cuda else "cpu"
    for s in range(0, n_tok, chunk_tokens):
        e = min(n_tok, s + chunk_tokens)
        h_c = h_valid[s:e].detach().requires_grad_(True)
        with torch.amp.autocast(dev_type, dtype=torch.bfloat16, enabled=use_amp):
            w_mat = item_emb_weight[1 : num_items + 1]
            logits = torch.matmul(h_c, w_mat.T)
        loss_c = F.cross_entropy(logits.float(), tgt_valid[s:e] - 1, reduction="sum") * inv_n
        loss_c.backward()
        grad_h[s:e] = h_c.grad
        total_loss += float(loss_c.detach())
    h_valid.backward(grad_h)
    return total_loss


def _train_neural_stage1(pack, val_gpu, model_name, d_model, dropout, lr, batch_size, max_epochs, patience, min_epochs, eval_every, seed, device, unmasked_eval):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = UnifiedSeqRecModel(
        model_name=model_name, num_items=pack.num_items, max_len=pack.max_len,
        d_model=d_model, n_layers=2, n_heads=2, dropout=dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    tr_in_g, tr_tgt_g, tr_ts_g, tr_dt_g = val_gpu
    n_tr = tr_in_g.shape[0]
    chunk_tok = 1536 if pack.num_items > 10000 else 2048
    use_amp = (device == "cuda")

    best_val, best_ep, no_imp = -1.0, 0, 0
    vs = pack.val_stage
    t0 = time.time()
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            sb, tb, tsb, dtb = tr_in_g[idx], tr_tgt_g[idx], tr_ts_g[idx], tr_dt_g[idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                h = model.encode(sb, tsb, dtb)
                valid = tb > 0
                h_valid = h[valid]
                tgt_valid = tb[valid]
            chunked_full_ce_backward(
                h_valid, tgt_valid, model.item_emb.weight, pack.num_items,
                chunk_tokens=chunk_tok, use_amp=use_amp,
            )
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        if ep % eval_every == 0 or ep == max_epochs:
            vm, _ = evaluate_fast(
                model, vs["ev_in"], vs["ev_ts"], vs["ev_dt"], vs["ev_tgt"],
                pack.val_masks, device, batch_size=512, mask_seen=(not unmasked_eval),
            )
            if vm["NDCG@10"] > best_val + 1e-4:
                best_val = vm["NDCG@10"]
                best_ep = ep
                no_imp = 0
            elif ep >= min_epochs:
                no_imp += eval_every
                if no_imp >= patience:
                    break

    sec = round(time.time() - t0, 2)
    del model, opt
    if device == "cuda":
        torch.cuda.empty_cache()
    return {"val_NDCG@10": round(best_val, 4), "best_epoch": best_ep, "time_sec": sec}


def _train_neural_stage2(pack, te_gpu, model_name, d_model, dropout, lr, batch_size, target_epochs, seed, device, unmasked_eval):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = UnifiedSeqRecModel(
        model_name=model_name, num_items=pack.num_items, max_len=pack.max_len,
        d_model=d_model, n_layers=2, n_heads=2, dropout=dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    tr_in_g, tr_tgt_g, tr_ts_g, tr_dt_g = te_gpu
    n_tr = tr_in_g.shape[0]
    chunk_tok = 1536 if pack.num_items > 10000 else 2048
    use_amp = (device == "cuda")

    t0 = time.time()
    for ep in range(1, target_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            sb, tb, tsb, dtb = tr_in_g[idx], tr_tgt_g[idx], tr_ts_g[idx], tr_dt_g[idx]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                h = model.encode(sb, tsb, dtb)
                valid = tb > 0
                h_valid = h[valid]
                tgt_valid = tb[valid]
            chunked_full_ce_backward(
                h_valid, tgt_valid, model.item_emb.weight, pack.num_items,
                chunk_tokens=chunk_tok, use_amp=use_amp,
            )
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    train_time = round(time.time() - t0, 2)
    ts = pack.te_stage
    wm = ts["warm_mask"]
    m_res, m_vecs = evaluate_fast(model, ts["ev_in"], ts["ev_ts"], ts["ev_dt"], ts["ev_tgt"], pack.te_masks, device, batch_size=512, mask_seen=True)
    out_seed = {"seed": seed, "epochs": target_epochs, "train_time_gpu_sec": train_time, **m_res}
    out_seed["warm_NDCG@10"] = round(float(np.mean(m_vecs["NDCG@10"][wm])), 4)
    out_seed["warm_Recall@10"] = round(float(np.mean(m_vecs["Recall@10"][wm])), 4)

    if unmasked_eval:
        u_res, u_vecs = evaluate_fast(model, ts["ev_in"], ts["ev_ts"], ts["ev_dt"], ts["ev_tgt"], pack.te_masks, device, batch_size=512, mask_seen=False)
        for mk, mv in u_res.items():
            out_seed[f"unmasked_{mk}"] = mv
        out_seed["unmasked_warm_NDCG@10"] = round(float(np.mean(u_vecs["NDCG@10"][wm])), 4)
        out_seed["unmasked_warm_Recall@10"] = round(float(np.mean(u_vecs["Recall@10"][wm])), 4)

    del model, opt
    if device == "cuda":
        torch.cuda.empty_cache()
    return out_seed


def run_safe_oom(fn, init_bs, **kwargs):
    bs = init_bs
    while bs >= 16:
        try:
            return fn(batch_size=bs, **kwargs), bs
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and bs >= 32:
                torch.cuda.empty_cache()
                gc.collect()
                bs = bs // 2
                print(f"    [OOM fallback] retrying with batch_size={bs}", flush=True)
            else:
                raise
    raise RuntimeError(f"OOM persisted at batch_size={bs}")


def run_neural_suite(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"V11 Temporal-Val Neural Suite on {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})", flush=True)

    out = {
        "protocol": "V11_GTS90_temporal_val_multiseed_L50",
        "grid": {"lr": LR_GRID, "d_model": D_GRID, "tune_seeds": TUNE_SEEDS, "test_seeds": TEST_SEEDS},
        "datasets": {},
    }
    if (not args.overwrite) and os.path.exists(OUT_NEURAL_JSON):
        try:
            out = json.load(open(OUT_NEURAL_JSON, encoding="utf-8"))
        except Exception:
            pass
    out.setdefault("datasets", {})

    t_all = time.time()
    for ds_name in args.datasets:
        seqs, n_u, n_i = load_dataset(ds_name)
        pack = TemporalValSeqDatasetPack(seqs, n_i, train_frac=0.90, max_len=50)
        unm_ev = ds_name in UNMASKED_PRIMARY
        dropout = 0.4 if ds_name == "KuaiRec" else (0.5 if "Amazon" in ds_name else 0.2)

        out["datasets"].setdefault(
            ds_name,
            {
                "n_val_users": pack.val_stage["n_eval"],
                "n_test_users": pack.te_stage["n_eval"],
                "n_warm_test_users": int(np.sum(pack.te_stage["warm_mask"])),
                "n_val_train_windows": int(pack.val_stage["tr_in"].shape[0]),
                "n_test_train_windows": int(pack.te_stage["tr_in"].shape[0]),
                "primary_mode": "unmasked" if unm_ev else "masked",
                "dropout": dropout,
                "models": {},
            },
        )
        print("\n" + "=" * 82)
        print(
            f"NEURAL V11 GTS-90% (TemporalVal): {ds_name} | ValWin={pack.val_stage['tr_in'].shape[0]:,} | "
            f"Val={pack.val_stage['n_eval']:,} | TeWin={pack.te_stage['tr_in'].shape[0]:,} | "
            f"Te={pack.te_stage['n_eval']:,} | drop={dropout}"
        )
        print("=" * 82, flush=True)

        vs = pack.val_stage
        val_gpu = (vs["tr_in"].to(device), vs["tr_tgt"].to(device), vs["tr_ts"].to(device), vs["tr_dt"].to(device))
        ts = pack.te_stage
        te_gpu = None

        for mname in args.models:
            m_blk = out["datasets"][ds_name]["models"].get(mname, {})
            if (not args.overwrite) and len(m_blk.get("per_seed", [])) >= len(TEST_SEEDS):
                print(f"  [Skip] {ds_name} | {mname} already done", flush=True)
                continue

            init_bs = 256 if (mname == "TiSASRec" and pack.num_items > 10000) else 512
            t_m0 = time.time()

            # Stage 1: Two-phase multi-seed temporal-validation tuning (T_val = P80 -> (P80, P90])
            # Phase 1: sweep all 6 configs on TUNE_SEEDS[0] (seed 42)
            grid_trials = []
            used_bs = init_bs
            for d_m in D_GRID:
                for lr_v in LR_GRID:
                    r0, used_bs = run_safe_oom(
                        _train_neural_stage1, init_bs,
                        pack=pack, val_gpu=val_gpu, model_name=mname, d_model=d_m, dropout=dropout,
                        lr=lr_v, max_epochs=args.grid_epochs, patience=args.grid_patience,
                        min_epochs=args.grid_min_epochs, eval_every=2, seed=TUNE_SEEDS[0], device=device, unmasked_eval=unm_ev,
                    )
                    init_bs = min(init_bs, used_bs)
                    grid_trials.append({
                        "d_model": d_m, "lr": lr_v, "seed": TUNE_SEEDS[0],
                        "val_NDCG@10": r0["val_NDCG@10"], "best_epoch": r0["best_epoch"],
                        "time_sec": r0["time_sec"],
                    })
                    print(f"    [Grid-P1 {ds_name} {mname}] d={d_m} lr={lr_v}: val={r0['val_NDCG@10']:.3f} ep={r0['best_epoch']} ({r0['time_sec']:.1f}s)", flush=True)

            # Phase 2: confirm top-2 configs on TUNE_SEEDS[1] (seed 102)
            ranked_p1 = sorted(grid_trials, key=lambda x: x["val_NDCG@10"], reverse=True)
            top2_confirm_trials = []
            best_val_mean, best_cfg, best_ep_mean = -1.0, None, 20
            for cand in ranked_p1[:2]:
                d_m, lr_v = cand["d_model"], cand["lr"]
                r1, used_bs = run_safe_oom(
                    _train_neural_stage1, init_bs,
                    pack=pack, val_gpu=val_gpu, model_name=mname, d_model=d_m, dropout=dropout,
                    lr=lr_v, max_epochs=args.grid_epochs, patience=args.grid_patience,
                    min_epochs=args.grid_min_epochs, eval_every=2, seed=TUNE_SEEDS[1], device=device, unmasked_eval=unm_ev,
                )
                init_bs = min(init_bs, used_bs)
                mean_v = 0.5 * (cand["val_NDCG@10"] + r1["val_NDCG@10"])
                mean_ep = 0.5 * (cand["best_epoch"] + r1["best_epoch"])
                top2_confirm_trials.append({
                    "d_model": d_m, "lr": lr_v,
                    "val_NDCG@10_mean": round(mean_v, 4),
                    "val_NDCG@10_per_seed": [cand["val_NDCG@10"], r1["val_NDCG@10"]],
                    "best_epochs": [cand["best_epoch"], r1["best_epoch"]],
                    "confirm_time_sec": r1["time_sec"],
                })
                print(f"    [Grid-P2 {ds_name} {mname}] d={d_m} lr={lr_v}: s102={r1['val_NDCG@10']:.3f} mean_val={mean_v:.3f} ep_avg={mean_ep:.1f} ({r1['time_sec']:.1f}s)", flush=True)
                if mean_v > best_val_mean:
                    best_val_mean = mean_v
                    best_cfg = {"d_model": d_m, "lr": lr_v, "dropout": dropout}
                    best_ep_mean = int(max(10, min(args.max_epochs, round(mean_ep))))

            # Free val_gpu on large datasets before loading te_gpu if needed, or load te_gpu lazily
            if te_gpu is None:
                te_gpu = (ts["tr_in"].to(device), ts["tr_tgt"].to(device), ts["tr_ts"].to(device), ts["tr_dt"].to(device))

            # Stage 2: Retrain winning config across 3 test seeds on full <= P90 for ep* epochs
            seed_res = []
            for sd in TEST_SEEDS:
                rs, used_bs = run_safe_oom(
                    _train_neural_stage2, init_bs,
                    pack=pack, te_gpu=te_gpu, model_name=mname, d_model=best_cfg["d_model"], dropout=dropout,
                    lr=best_cfg["lr"], target_epochs=best_ep_mean, seed=sd, device=device, unmasked_eval=unm_ev,
                )
                init_bs = min(init_bs, used_bs)
                seed_res.append(rs)

            mets = ["Recall@10", "NDCG@10", "Recall@20", "NDCG@20", "warm_Recall@10", "warm_NDCG@10", "train_time_gpu_sec"]
            if unm_ev:
                mets += ["unmasked_Recall@10", "unmasked_NDCG@10", "unmasked_Recall@20", "unmasked_NDCG@20", "unmasked_warm_Recall@10", "unmasked_warm_NDCG@10"]
            agg = {
                "best_cfg": best_cfg,
                "tuned_epochs": best_ep_mean,
                "val_NDCG@10_mean": round(best_val_mean, 4),
                "train_specs": {
                    "n_layers": 2, "n_heads": 2, "dropout": dropout, "weight_decay": 1e-4,
                    "optimizer": "AdamW", "grad_clip": 5.0, "batch_size": used_bs,
                    "grid_epochs": args.grid_epochs, "grid_patience": args.grid_patience,
                    "grid_min_epochs": args.grid_min_epochs, "tune_seeds": TUNE_SEEDS, "test_seeds": TEST_SEEDS,
                },
                "grid_trials": grid_trials,
                "top2_confirm_trials": top2_confirm_trials,
                "grid_tune_sec": round(sum(x["time_sec"] for x in grid_trials) + sum(x["confirm_time_sec"] for x in top2_confirm_trials), 2),
                "total_wall_sec": round(time.time() - t_m0, 2),
                "per_seed": seed_res,
            }
            for met in mets:
                vals = [r[met] for r in seed_res]
                agg[f"{met}_mean"] = round(float(np.mean(vals)), 4)
                agg[f"{met}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)

            out["datasets"][ds_name]["models"][mname] = agg
            pk = "unmasked_NDCG@10_mean" if unm_ev else "NDCG@10_mean"
            ps = "unmasked_NDCG@10_std" if unm_ev else "NDCG@10_std"
            pw = "unmasked_warm_NDCG@10_mean" if unm_ev else "warm_NDCG@10_mean"
            print(
                f"  {mname:11s} | cfg=(d={best_cfg['d_model']}, lr={best_cfg['lr']}, ep={best_ep_mean}) | "
                f"N@10={agg[pk]:6.3f}±{agg[ps]:.3f} (warm={agg[pw]:6.3f}) | "
                f"1-seed={agg['train_time_gpu_sec_mean']:5.1f}s | grid={agg['grid_tune_sec']:6.1f}s",
                flush=True,
            )
            out["total_elapsed_sec"] = round(time.time() - t_all, 2)
            with open(OUT_NEURAL_JSON, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2, ensure_ascii=False)

        del pack, val_gpu, te_gpu
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    print(f"\nALL V11 NEURAL EXPERIMENTS COMPLETE in {time.time() - t_all:.1f}s -> {OUT_NEURAL_JSON}", flush=True)


def run_flashback_gts90(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"V11 GTS_90 3-Seed Flashback GPU Ablation on {device}", flush=True)
    out = {"protocol": "GTS_90_L50_temporal_val_3seed", "datasets": {}}
    if (not args.overwrite) and os.path.exists(OUT_FLASH_JSON):
        try:
            out = json.load(open(OUT_FLASH_JSON, encoding="utf-8"))
        except Exception:
            pass

    variants = [
        ("Flashback_TimeOnly", False, True),
        ("Flashback_NoCosine", True, False),
        ("Flashback_Full", True, True),
    ]
    for ds_name in ("Foursquare-TKY", "Gowalla"):
        if (not args.overwrite) and ds_name in out["datasets"] and len(out["datasets"][ds_name]) == 3:
            print(f"  [Skip] Flashback {ds_name} already completed", flush=True)
            continue
        seqs, n_u, n_i = load_dataset(ds_name)
        coords_rad = torch.from_numpy(load_or_build_item_coords(ds_name))
        pack = TemporalValSeqDatasetPack(seqs, n_i, train_frac=0.90, max_len=50)
        vs, ts = pack.val_stage, pack.te_stage
        val_masks = pack.val_masks
        te_masks = pack.te_masks
        out["datasets"][ds_name] = {}

        bs = 256 if ds_name == "Foursquare-TKY" else 512
        lr = 1e-3
        d_model = 64
        dropout = 0.2
        alpha_t = 0.1
        beta_s = 0.1
        chunk_tok = 1024 if n_i > 10000 else 2048

        for vname, use_sp, use_cos in variants:
            # Find optimal epoch on temporal val seed 42
            t_val0 = time.time()
            torch.manual_seed(42)
            np.random.seed(42)
            if device == "cuda":
                torch.cuda.manual_seed_all(42)
            mv = FlashbackModel(
                n_users=len(seqs), num_items=n_i, coords_rad=coords_rad,
                d_model=d_model, dropout=dropout, alpha_t=alpha_t, beta_s=beta_s,
                use_spatial=use_sp, use_cosine=use_cos,
            ).to(device)
            opt = torch.optim.AdamW(mv.parameters(), lr=lr, weight_decay=1e-4)
            v_in_g, v_tgt_g = vs["tr_in"].to(device), vs["tr_tgt"].to(device)
            v_days_g, v_u_g = vs["tr_days"].to(device), vs["tr_u"].to(device)
            n_tr_v = v_in_g.shape[0]
            best_v, best_ep, no_imp = -1.0, 20, 0
            for ep in range(1, 51):
                mv.train()
                perm = torch.randperm(n_tr_v, device=device)
                for i in range(0, n_tr_v, bs):
                    idx = perm[i : i + bs]
                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                        h = mv.encode(v_in_g[idx], v_days_g[idx], v_u_g[idx])
                        valid = v_tgt_g[idx] > 0
                        h_valid = h[valid]
                        tgt_valid = v_tgt_g[idx][valid]
                    chunked_full_ce_backward(
                        h_valid, tgt_valid, mv.item_emb.weight, n_i,
                        chunk_tokens=chunk_tok, use_amp=(device == "cuda"),
                    )
                    torch.nn.utils.clip_grad_norm_(mv.parameters(), 5.0)
                    opt.step()
                if ep % 2 == 0:
                    vm, _ = evaluate_fast(
                        mv, vs["ev_in"], None, None, vs["ev_tgt"], val_masks,
                        device, batch_size=512, mask_seen=False, u_t=vs["ev_u"], is_flashback=True, days_t=vs["ev_days"],
                    )
                    if vm["NDCG@10"] > best_v + 1e-4:
                        best_v, best_ep, no_imp = vm["NDCG@10"], ep, 0
                    elif ep >= 16:
                        no_imp += 2
                        if no_imp >= 8:
                            break
            best_ep = max(12, min(50, best_ep))
            print(f"  [Flashback {ds_name} val] {vname:18s} | best_ep={best_ep} | val_N@10={best_v:.3f} ({time.time() - t_val0:.1f}s)", flush=True)
            del mv, opt, v_in_g, v_tgt_g, v_days_g, v_u_g
            torch.cuda.empty_cache()

            # 3-seed test on <= T_90 for best_ep
            t_in_g, t_tgt_g = ts["tr_in"].to(device), ts["tr_tgt"].to(device)
            t_days_g, t_u_g = ts["tr_days"].to(device), ts["tr_u"].to(device)
            n_tr_t = t_in_g.shape[0]
            seed_res = []
            for sd in TEST_SEEDS:
                torch.manual_seed(sd)
                np.random.seed(sd)
                if device == "cuda":
                    torch.cuda.manual_seed_all(sd)
                mt = FlashbackModel(
                    n_users=len(seqs), num_items=n_i, coords_rad=coords_rad,
                    d_model=d_model, dropout=dropout, alpha_t=alpha_t, beta_s=beta_s,
                    use_spatial=use_sp, use_cosine=use_cos,
                ).to(device)
                opt = torch.optim.AdamW(mt.parameters(), lr=lr, weight_decay=1e-4)
                t0 = time.time()
                for ep in range(1, best_ep + 1):
                    mt.train()
                    perm = torch.randperm(n_tr_t, device=device)
                    for i in range(0, n_tr_t, bs):
                        idx = perm[i : i + bs]
                        opt.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                            h = mt.encode(t_in_g[idx], t_days_g[idx], t_u_g[idx])
                            valid = t_tgt_g[idx] > 0
                            h_valid = h[valid]
                            tgt_valid = t_tgt_g[idx][valid]
                        chunked_full_ce_backward(
                            h_valid, tgt_valid, mt.item_emb.weight, n_i,
                            chunk_tokens=chunk_tok, use_amp=(device == "cuda"),
                        )
                        torch.nn.utils.clip_grad_norm_(mt.parameters(), 5.0)
                        opt.step()
                elapsed = round(time.time() - t0, 2)
                mr, _ = evaluate_fast(mt, ts["ev_in"], None, None, ts["ev_tgt"], te_masks, device, batch_size=512, mask_seen=True, u_t=ts["ev_u"], is_flashback=True, days_t=ts["ev_days"])
                ur, _ = evaluate_fast(mt, ts["ev_in"], None, None, ts["ev_tgt"], te_masks, device, batch_size=512, mask_seen=False, u_t=ts["ev_u"], is_flashback=True, days_t=ts["ev_days"])
                seed_res.append({
                    "seed": sd, "epochs": best_ep, "train_time_gpu_sec": elapsed,
                    **mr, **{f"unmasked_{k}": v for k, v in ur.items()},
                })
                del mt, opt
                torch.cuda.empty_cache()
            del t_in_g, t_tgt_g, t_days_g, t_u_g
            torch.cuda.empty_cache()

            agg = {"tuned_epochs": best_ep, "val_unmasked_NDCG@10": round(best_v, 4), "per_seed": seed_res}
            for met in ("Recall@10", "NDCG@10", "unmasked_Recall@10", "unmasked_NDCG@10"):
                vals = [r[met] for r in seed_res]
                agg[f"{met}_mean"] = round(float(np.mean(vals)), 4)
                agg[f"{met}_std"] = round(float(np.std(vals, ddof=1)), 4)
            out["datasets"][ds_name][vname] = agg
            print(
                f"  [Flashback {ds_name}] {vname:18s} | ep={best_ep} | "
                f"Mask R@10={agg['Recall@10_mean']:.2f}±{agg['Recall@10_std']:.2f} N@10={agg['NDCG@10_mean']:.2f}±{agg['NDCG@10_std']:.2f} | "
                f"Unm R@10={agg['unmasked_Recall@10_mean']:.2f}±{agg['unmasked_Recall@10_std']:.2f} N@10={agg['unmasked_NDCG@10_mean']:.2f}±{agg['unmasked_NDCG@10_std']:.2f}",
                flush=True,
            )
            with open(OUT_FLASH_JSON, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"\nALL V11 FLASHBACK GTS_90 ABLATIONS COMPLETE -> {OUT_FLASH_JSON}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["neural", "flashback", "both"], default="neural")
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--grid_epochs", type=int, default=26)
    parser.add_argument("--grid_patience", type=int, default=4)
    parser.add_argument("--grid_min_epochs", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true", default=False)
    args = parser.parse_args()

    if args.part in ("neural", "both"):
        run_neural_suite(args)
    if args.part in ("flashback", "both"):
        run_flashback_gts90(args)


if __name__ == "__main__":
    main()
