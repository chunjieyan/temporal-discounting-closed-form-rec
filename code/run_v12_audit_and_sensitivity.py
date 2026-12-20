"""
V12 Audit & Sensitivity Experiment Suite (DMKD Reproducibility Suite)
==============================================================================
Strictly isolated from V1..V11 outputs; writes exclusively to:
  p0_experiments/results/v12_audit_and_sensitivity_results.json

Covers every empirical item in the V12 revision plan:
  - Module A (N1): GTS_90 Last & Successive target sensitivity (Gusak et al., 2025),
    LOO -> GTS_90 decomposition under First / Last / Successive targets, and
    calendar target-gap bucketed ML - Exp (<1d, 1-7d, 7-30d, >30d).
  - Module B (N4): Empirical kernel weight similarity (Pearson r, Spearman rho,
    cosine, MAE, P95/max abs diff) over observed training & inference lags +
    Top-10 list Jaccard / Rank-1 agreement between selected Exp and ML.
  - Module C (N5): Joint validation-selected L_max* in {20, 50, 200, Full} check.
  - Module D (N6): Same-timestamp tie-breaking sensitivity (orig vs item_id_asc
    vs 3 random tie permutations) on ML-1M and Amazon Toys/Beauty/Sports.
  - Module E (N7): Exact 2^3 factorial & order-invariant Shapley decomposition
    of LOO -> GTS_90 (Cohort + Shapley[Target Gap, Cross-Leak, Cold Turnover])
    plus Order A vs Order B/C comparisons.
  - Module F (N8): Validation-selection noise diagnostic (Test Oracle gap and
    B=500 validation-user bootstrap selection SD vs |ML - Exp|).
  - Module G (N9 & N10): Validation-selected periodic beta* test delta,
    Gowalla ML+ACT-R ARP@10 mechanistic breakdown, and single-fit vs full-grid
    CPU/GPU compute timing parity.
"""

import argparse
import gc
import json
import math
import os
import time
import numpy as np
import scipy.sparse as sp
from scipy.stats import pearsonr, spearmanr
import torch

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from core import (
    ALL_DATASET_PATHS,
    P0_RES_DIR,
    load_dataset,
    holm_correction,
    _csr_to_torch_gpu,
)
from run_e1_closed_form import compute_causal_trend_counts
from run_v3_part2_widened_grid_and_osc import damped_osc_factor
from run_v4_part2_controls_and_robustness import build_actr_log1p_sparse_custom
from run_v11_closed_form_main import (
    DATASETS,
    UNMASKED_PRIMARY,
    TAU_GRID_6,
    POS_INF_CURVE_HORIZONS,
    POS_INF_CURVE_LABELS,
    POS_TR_HORIZONS,
    POS_TR_LABELS,
    POS_INF_TUNE_HORIZONS,
    POS_INF_TUNE_LABELS,
    tau_lbl,
    eval_kernel_v11,
    paired_stats_v11,
    build_split_bundle_v11,
    prepare_bundle_arrays,
    build_seen_csr,
    build_X_pos,
    build_X_rt,
    solve_W_matrix,
    block2x2_gpu_spd_inverse,
    block_cublas_W,
    eval_from_W,
    fit_and_eval_v11,
)
from run_v11_lmax_and_secondary import (
    prebuild_edge_chunks,
    solve_W_from_chunks,
    prepare_inf_only,
    get_top10_and_vec,
    get_actr_top10_gts,
)
from v4_helpers import _metrics_from_topk20

OUT_JSON = os.path.join(P0_RES_DIR, "v12_audit_and_sensitivity_results.json")
TIE_DATASETS = ["MovieLens-1M", "Amazon_Toys", "Amazon_Beauty", "Amazon_Sports"]
GAP_BUCKETS = [("<1d", 0.0, 1.0), ("1-7d", 1.0, 7.0), ("7-30d", 7.0, 30.0), (">30d", 30.0, 1e18)]
CORE_3_KERNELS = [
    ("Constant", [None]),
    ("Pure_Exp", [None]),
    ("ML_Exact", [0.30, 0.55, 0.80]),
]


# ============================================================================
# Fast Batched Evaluation Helper (Pre-Cached Sparse/Mask Blocks + Resident W_g)
# ============================================================================
def solve_W_fast(pre, num_items, reg_weight, beta, w_src_raw, scb=None, w_tgt=None, gpu_direct_thresh=13000):
    """Exact SPD ridge solve keeping peak VRAM strictly <= 1.6 GB (zero Windows WDDM thrashing)."""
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
    K_sp = (S.T @ T).tocsc()
    del S, T

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if torch.cuda.is_available() and num_items <= gpu_direct_thresh:
        try:
            G_t = torch.from_numpy(G).to(device="cuda", dtype=torch.float32)
            del G
            torch.linalg.cholesky(G_t, out=G_t)
            W_np = np.empty((num_items, num_items), dtype=np.float32, order="C")
            cb = 2048
            for c0 in range(0, num_items, cb):
                c1 = min(num_items, c0 + cb)
                Kc = torch.from_numpy(K_sp[:, c0:c1].toarray().astype(np.float32, copy=False)).to("cuda")
                Wc = torch.cholesky_solve(Kc, G_t, upper=False)
                W_np[:, c0:c1] = Wc.cpu().numpy()
                del Kc, Wc
            del G_t, K_sp
            torch.cuda.empty_cache()
            return {"W_np": W_np}
        except RuntimeError:
            torch.cuda.empty_cache()

    P_np = block2x2_gpu_spd_inverse(G)
    del G
    W_np = block_cublas_W(P_np, K_sp.tocsr(), order="F")
    del P_np, K_sp
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"W_np": W_np}


def prebuild_seen_blocks(seen_csr, n_q, b_q):
    """Pre-extract contiguous COO seen-mask pairs ONCE per target on CPU int64."""
    if seen_csr is None:
        return None
    blocks = []
    for q0 in range(0, n_q, b_q):
        q1 = min(n_q, q0 + b_q)
        sc = seen_csr[q0:q1].tocoo()
        if sc.nnz > 0:
            blocks.append((torch.from_numpy(sc.row.astype(np.int64)), torch.from_numpy(sc.col.astype(np.int64))))
        else:
            blocks.append(None)
    return blocks


def prebuild_csr_chunks(X_sp, b_q):
    """Pre-slice a CSR query matrix into contiguous PyTorch sparse CPU tensors ONCE."""
    n_q = X_sp.shape[0]
    chunks = []
    for q0 in range(0, n_q, b_q):
        q1 = min(n_q, q0 + b_q)
        coo = X_sp[q0:q1].tocoo()
        idx = torch.from_numpy(np.vstack((coo.row, coo.col)).astype(np.int64))
        val = torch.from_numpy(coo.data.astype(np.float32))
        chunks.append(torch.sparse_coo_tensor(idx, val, size=(q1 - q0, X_sp.shape[1]), dtype=torch.float32).coalesce())
    return chunks


def eval_queries_fast(
    W_h, n_i, X_dict, targets, seen_csr=None, eval_masked=False, eval_unmasked=True,
    col_chunk=2048, b_q=2048, seen_blocks_pre=None, chunks_pre=None, W_gpu_pre=None
):
    """
    Fast GPU evaluation over X_dict using resident C-contiguous W_g (<=1.5 GB even for Gowalla)
    and optional pre-sliced sparse query chunks + pre-extracted seen_blocks.
    """
    keys = list(X_dict.keys())
    if not keys:
        return {}
    n_q = X_dict[keys[0]].shape[0]
    tgt_col = np.asarray(targets, dtype=np.int32)[:, None]
    use_cuda = torch.cuda.is_available()
    dev = "cuda" if use_cuda else "cpu"

    def _pack(tk_np):
        r10, n10, r20, n20 = _metrics_from_topk20(tk_np, tgt_col)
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

    W_g = W_gpu_pre
    own_Wg = False
    if W_g is None and use_cuda:
        if "W_g" in W_h:
            W_g = W_h["W_g"].to(dev)
            own_Wg = True
        elif "W_np" in W_h and n_i <= 13000 and W_h["W_np"].flags["C_CONTIGUOUS"]:
            try:
                W_g = torch.from_numpy(W_h["W_np"]).to(dev)
                own_Wg = True
            except RuntimeError:
                torch.cuda.empty_cache()
                W_g = None

    out = {}
    if use_cuda and W_g is not None:
        sb = seen_blocks_pre if seen_blocks_pre is not None else (prebuild_seen_blocks(seen_csr, n_q, b_q) if (eval_masked and seen_csr is not None) else None)
        for k in keys:
            Xk = X_dict[k]
            ch_list = chunks_pre[k] if (chunks_pre is not None and k in chunks_pre) else None
            tk_u = np.empty((n_q, 20), dtype=np.int32) if eval_unmasked else None
            tk_m = np.empty((n_q, 20), dtype=np.int32) if eval_masked else None
            for bi, q0 in enumerate(range(0, n_q, b_q)):
                q1 = min(n_q, q0 + b_q)
                Xb = ch_list[bi].to(dev) if ch_list is not None else _csr_to_torch_gpu(Xk[q0:q1])
                sub = torch.sparse.mm(Xb, W_g)
                del Xb
                if eval_unmasked:
                    _, tk = torch.topk(sub, 20, dim=1)
                    tk_u[q0:q1] = tk.cpu().numpy().astype(np.int32)
                    del tk
                if eval_masked:
                    if sb is not None and sb[bi] is not None:
                        sr_c, sc_c = sb[bi]
                        sub[sr_c.to(dev), sc_c.to(dev)] = -1e30
                    _, tk = torch.topk(sub, 20, dim=1)
                    tk_m[q0:q1] = tk.cpu().numpy().astype(np.int32)
                    del tk
                del sub
            out[k] = {
                "masked": _pack(tk_m) if eval_masked else None,
                "unmasked": _pack(tk_u) if eval_unmasked else None,
            }
        if own_Wg:
            del W_g
            torch.cuda.empty_cache()
        return out

    # Fallback column-chunked path (CPU or Fortran W_np or OOM)
    W_np = W_h["W_np"]
    b_qc = 6000
    k_per_pass = max(1, 100000 // max(n_q, 1))
    for k0 in range(0, len(keys), k_per_pass):
        sub_keys = keys[k0 : k0 + k_per_pass]
        n_sk = len(sub_keys)
        bv_u = [torch.full((n_q, 20), -1e30, device=dev, dtype=torch.float32) for _ in range(n_sk)] if eval_unmasked else None
        bi_u = [torch.zeros((n_q, 20), device=dev, dtype=torch.int64) for _ in range(n_sk)] if eval_unmasked else None
        bv_m = [torch.full((n_q, 20), -1e30, device=dev, dtype=torch.float32) for _ in range(n_sk)] if eval_masked else None
        bi_m = [torch.zeros((n_q, 20), device=dev, dtype=torch.int64) for _ in range(n_sk)] if eval_masked else None

        q_ranges = [(q0, min(n_q, q0 + b_qc)) for q0 in range(0, n_q, b_qc)]
        X_gpu_grid = [[_csr_to_torch_gpu(X_dict[k][q0:q1]) for q0, q1 in q_ranges] for k in sub_keys] if use_cuda else None

        for c0 in range(0, n_i, col_chunk):
            c1 = min(n_i, c0 + col_chunk)
            k_top = min(20, c1 - c0)
            Wc_np = np.ascontiguousarray(W_np[:, c0:c1])
            Wc_g = torch.from_numpy(Wc_np).to(dev) if use_cuda else None
            seen_col_blocks = None
            if eval_masked and seen_csr is not None:
                sc_c = seen_csr[:, c0:c1].tocsr()
                seen_col_blocks = []
                for q0, q1 in q_ranges:
                    sc = sc_c[q0:q1].tocoo()
                    seen_col_blocks.append((torch.from_numpy(sc.row.astype(np.int64)).to(dev), torch.from_numpy(sc.col.astype(np.int64)).to(dev)) if sc.nnz > 0 else None)

            for ki, k in enumerate(sub_keys):
                Xk = X_dict[k]
                for qi, (q0, q1) in enumerate(q_ranges):
                    sub = torch.sparse.mm(X_gpu_grid[ki][qi], Wc_g) if use_cuda else torch.from_numpy((Xk[q0:q1] @ Wc_np).astype(np.float32, copy=False))
                    if eval_unmasked:
                        vc, ic = torch.topk(sub, k_top, dim=1)
                        mv = torch.cat([bv_u[ki][q0:q1], vc], dim=1)
                        mi = torch.cat([bi_u[ki][q0:q1], ic + c0], dim=1)
                        nv, pos = torch.topk(mv, 20, dim=1)
                        bv_u[ki][q0:q1] = nv
                        bi_u[ki][q0:q1] = torch.gather(mi, 1, pos)
                        del vc, ic, mv, mi, nv, pos
                    if eval_masked:
                        if seen_col_blocks is not None and seen_col_blocks[qi] is not None:
                            sr_g, sc_g = seen_col_blocks[qi]
                            sub[sr_g, sc_g] = -1e30
                        vc, ic = torch.topk(sub, k_top, dim=1)
                        mv = torch.cat([bv_m[ki][q0:q1], vc], dim=1)
                        mi = torch.cat([bi_m[ki][q0:q1], ic + c0], dim=1)
                        nv, pos = torch.topk(mv, 20, dim=1)
                        bv_m[ki][q0:q1] = nv
                        bi_m[ki][q0:q1] = torch.gather(mi, 1, pos)
                        del vc, ic, mv, mi, nv, pos
                    del sub
            del Wc_g, seen_col_blocks

        for ki, k in enumerate(sub_keys):
            out[k] = {
                "masked": _pack(bi_m[ki].cpu().numpy().astype(np.int32)) if eval_masked else None,
                "unmasked": _pack(bi_u[ki].cpu().numpy().astype(np.int32)) if eval_unmasked else None,
            }
        del X_gpu_grid, bv_u, bi_u, bv_m, bi_m
        if use_cuda:
            torch.cuda.empty_cache()
    return out


def aggregate_macro_by_user(vec_events, user_ids, n_users):
    """Aggregate event-level NDCG@10 to macro per-user mean NDCG@10."""
    sums = np.bincount(user_ids, weights=vec_events, minlength=n_users).astype(np.float64)
    cnts = np.bincount(user_ids, minlength=n_users).astype(np.float64)
    return sums / np.maximum(cnts, 1.0)


def build_target_inf_arrays(eval_records, n_i, max_seq_len=50):
    """
    eval_records: list of (local_user_id, prefix_events, target_event)
    Returns inf_pre dict + seen_csr + user_ids + gaps_days.
    """
    n_q = len(eval_records)
    inf_u, inf_i, inf_pos, inf_dt = [], [], [], []
    targets = np.zeros(n_q, dtype=np.int32)
    user_ids = np.zeros(n_q, dtype=np.int32)
    gaps_days = np.zeros(n_q, dtype=np.float64)
    seen_r, seen_c = [], []

    for q_idx, (uid, pref, tgt) in enumerate(eval_records):
        user_ids[q_idx] = uid
        targets[q_idx] = tgt[1]
        gaps_days[q_idx] = max(0.0, (tgt[0] - pref[-1][0]) / 86400.0)
        ss = set(x[1] for x in pref)
        if ss:
            seen_r.extend([q_idx] * len(ss))
            seen_c.extend(ss)
        tr = pref[-max_seq_len:] if (max_seq_len is not None and len(pref) > max_seq_len) else pref
        m = len(tr)
        ts_tr = np.array([x[0] for x in tr], dtype=np.float64) / 86400.0
        inf_u.append(np.full(m, q_idx, dtype=np.int32))
        inf_i.append(np.array([x[1] for x in tr], dtype=np.int32))
        inf_pos.append(np.arange(m - 1, -1, -1, dtype=np.float64))
        inf_dt.append(np.maximum(0.0, ts_tr[-1] - ts_tr))

    inf_pre = {
        "n_users": n_q,
        "inf_u": np.concatenate(inf_u),
        "inf_i": np.concatenate(inf_i),
        "inf_pos": np.concatenate(inf_pos),
        "inf_dt": np.concatenate(inf_dt),
        "test_target": targets,
        "user_ids": user_ids,
        "gaps_days": gaps_days,
    }
    seen_csr = sp.csr_matrix((np.ones(len(seen_r), dtype=np.uint8), (seen_r, seen_c)), shape=(n_q, n_i), dtype=np.uint8)
    return inf_pre, seen_csr


def build_gts90_multi_target_bundles(sequences, n_i, max_seq_len=50):
    """
    Constructs First, Last, and Successive target bundles strictly under GTS_90 (T_80 -> T_90).
    Training prefixes remain strictly <= T_80 (val) and <= T_90 (test) for ALL three targets!
    """
    all_ts = np.concatenate([[x[0] for x in s] for s in sequences])
    t_val = float(np.percentile(all_ts, 80.0))
    t_cut = float(np.percentile(all_ts, 90.0))

    val_train_seqs, te_train_seqs = [], []
    val_first, val_last, val_succ = [], [], []
    te_first, te_last, te_succ = [], [], []
    gts_user_indices = []

    val_uid, te_uid = 0, 0
    for u_idx, s in enumerate(sequences):
        hv = [x for x in s if x[0] <= t_val]
        fv = [x for x in s if t_val < x[0] <= t_cut]
        if len(hv) >= 2:
            val_train_seqs.append(hv + [(t_val + 1.0, -1)])
            if len(fv) >= 1:
                val_first.append((val_uid, hv, fv[0]))
                val_last.append((val_uid, hv + fv[:-1], fv[-1]))
                for k in range(len(fv)):
                    val_succ.append((val_uid, hv + fv[:k], fv[k]))
                val_uid += 1

        ht = [x for x in s if x[0] <= t_cut]
        ft = [x for x in s if x[0] > t_cut]
        if len(ht) >= 2:
            te_train_seqs.append(ht + [(t_cut + 1.0, -1)])
            if len(ft) >= 1:
                te_first.append((te_uid, ht, ft[0]))
                te_last.append((te_uid, ht + ft[:-1], ft[-1]))
                for k in range(len(ft)):
                    te_succ.append((te_uid, ht + ft[:k], ft[k]))
                gts_user_indices.append(u_idx)
                te_uid += 1

    trained_items = set(x[1] for seq in te_train_seqs for x in seq[:-1])
    meta_targets = {}
    out_val, out_te = {}, {}
    for tname, vrec, trec in [("First", val_first, te_first), ("Last", val_last, te_last), ("Successive", val_succ, te_succ)]:
        inf_v, seen_v = build_target_inf_arrays(vrec, n_i, max_seq_len=max_seq_len)
        inf_t, seen_t = build_target_inf_arrays(trec, n_i, max_seq_len=max_seq_len)
        out_val[tname] = (inf_v, seen_v, val_uid)
        out_te[tname] = (inf_t, seen_t, te_uid)
        warm_q = np.array([r[2][1] in trained_items for r in trec], dtype=bool)
        rep_q = np.array([r[2][1] in {x[1] for x in r[1]} for r in trec], dtype=bool)
        meta_targets[tname] = {
            "n_val_users": val_uid,
            "n_val_queries": len(vrec),
            "n_test_users": te_uid,
            "n_test_queries": len(trec),
            "median_gap_days": round(float(np.median(inf_t["gaps_days"])), 2),
            "mean_gap_days": round(float(np.mean(inf_t["gaps_days"])), 2),
            "cold_target_pct": round(100.0 * float(np.mean(~warm_q)), 2),
            "repeat_pct": round(100.0 * float(np.mean(rep_q)), 2),
        }

    return {
        "t_val": t_val,
        "t_cut": t_cut,
        "val_train_seqs": val_train_seqs,
        "te_train_seqs": te_train_seqs,
        "gts_user_indices": gts_user_indices,
        "trained_items": trained_items,
        "val_targets": out_val,
        "te_targets": out_te,
        "meta_targets": meta_targets,
    }


def _gap_bucket_stats(vec_ml, vec_exp, gaps_days):
    out = {}
    for bname, lo, hi in GAP_BUCKETS:
        if lo == 0.0:
            msk = (gaps_days >= lo) & (gaps_days < hi)
        else:
            msk = (gaps_days >= lo) & (gaps_days < hi)
        n_b = int(np.sum(msk))
        if n_b >= 10:
            st = paired_stats_v11(vec_ml[msk], vec_exp[msk], n_boot=2000)
            out[bname] = {
                "n": n_b,
                "exp_mean": round(float(np.mean(vec_exp[msk])), 4),
                "ml_mean": round(float(np.mean(vec_ml[msk])), 4),
                "abs_diff": st["abs_diff"],
                "rel_pct": st["rel_pct"],
                "p_ttest": st["p_ttest"],
                "ci95": st["ci95"],
                "mde80_abs": st["mde80_abs"],
                "equiv_abs_05pp": st["equiv_abs_05pp"],
            }
        else:
            out[bname] = {"n": n_b, "exp_mean": None, "ml_mean": None, "abs_diff": None}
    return out


# ============================================================================
# Modules A (N1) + F (N8): Multi-Target GTS_90 + Gap Buckets + Selection Noise
# ============================================================================
def run_module_A_and_F(ds_name, seqs, n_i, base_cfg, v11_cf_ds):
    t0 = time.time()
    reg, beta, win_days = float(base_cfg["reg_weight"]), float(base_cfg["beta"]), float(base_cfg["window_days"])
    tau_grid = TAU_GRID_6[ds_name]
    eval_unm = ds_name in UNMASKED_PRIMARY
    eval_msk = not eval_unm
    prim_key = "unmasked" if eval_unm else "masked"

    mb = build_gts90_multi_target_bundles(seqs, n_i, max_seq_len=50)
    # Prepare training CSR arrays ONCE
    pre_val, _ = prepare_bundle_arrays({"train_seqs": mb["val_train_seqs"], "eval_seqs": mb["val_train_seqs"][:1]}, win_days, max_seq_len=50)
    pre_te, _ = prepare_bundle_arrays({"train_seqs": mb["te_train_seqs"], "eval_seqs": mb["te_train_seqs"][:1]}, win_days, max_seq_len=50)
    scb_val = np.power(pre_val["src_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None
    wt_val = np.power(pre_val["tgt_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None
    scb_te = np.power(pre_te["src_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None
    wt_te = np.power(pre_te["tgt_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None

    targets_list = ["First", "Last", "Successive"]
    b_q_use = 2048 if n_i <= 14000 else 1500
    # Prebuild positional query matrices, seen-mask blocks, and sparse query chunks ONCE per target!
    X_pos_val = {t: {f"pos|{l}": build_X_pos(mb["val_targets"][t][0], n_i, ti) for l, ti in zip(POS_INF_CURVE_LABELS, POS_INF_CURVE_HORIZONS)} for t in targets_list}
    X_pos_te = {t: {f"pos|{l}": build_X_pos(mb["te_targets"][t][0], n_i, ti) for l, ti in zip(POS_INF_CURVE_LABELS, POS_INF_CURVE_HORIZONS)} for t in targets_list}
    seen_blk_val = {t: (prebuild_seen_blocks(mb["val_targets"][t][1], mb["val_targets"][t][0]["n_users"], b_q_use) if eval_msk else None) for t in targets_list}
    seen_blk_te = {t: (prebuild_seen_blocks(mb["te_targets"][t][1], mb["te_targets"][t][0]["n_users"], b_q_use) if eval_msk else None) for t in targets_list}
    chunks_pos_val = {t: {k: prebuild_csr_chunks(xsp, b_q_use) for k, xsp in X_pos_val[t].items()} for t in targets_list}
    chunks_pos_te_first = {k: prebuild_csr_chunks(xsp, b_q_use) for k, xsp in X_pos_te["First"].items()}

    W_const_val, W_const_te = None, None
    res_targets = {t: {"meta": mb["meta_targets"][t], "train_only": {}, "both": {}, "positional_only": {}, "stats": {}} for t in targets_list}
    test_vecs_macro = {t: {"train_only": {}, "both": {}} for t in targets_list}
    test_vecs_events = {t: {"train_only": {}, "both": {}} for t in targets_list}
    n8_mats = {"train_only": {}, "both": {}}

    def _upload_W_once(W_h):
        if not torch.cuda.is_available():
            return None
        if "W_g" in W_h:
            return W_h["W_g"].to("cuda")
        if "W_np" in W_h and n_i <= 13000 and W_h["W_np"].flags["C_CONTIGUOUS"]:
            try:
                return torch.from_numpy(W_h["W_np"]).to("cuda")
            except RuntimeError:
                torch.cuda.empty_cache()
                return None
        return None

    for kn, shape_list in CORE_3_KERNELS:
        taus_eval = [None] if kn == "Constant" else tau_grid
        best_tr = {t: (-1.0, None) for t in targets_list}
        best_bo = {t: (-1.0, None) for t in targets_list}
        v_rows_tr, t_rows_tr, cfg_tr_list = [], [], []
        v_rows_bo, t_rows_bo, cfg_bo_list = [], [], []

        # Pass 1: Validation sweep across all 3 targets (First, Last, Successive)
        for shp in shape_list:
            X_rt_val = {
                t: ({"rt|inf": build_X_rt(mb["val_targets"][t][0], n_i, "Constant", None, None)} if kn == "Constant"
                    else {f"rt|{tau_lbl(tq)}": build_X_rt(mb["val_targets"][t][0], n_i, kn, tq, shp) for tq in tau_grid})
                for t in targets_list
            }
            chunks_rt_val = {t: {k: prebuild_csr_chunks(xsp, b_q_use) for k, xsp in X_rt_val[t].items()} for t in targets_list}
            for t_tr in taus_eval:
                is_flat = (kn == "Constant" or t_tr is None)
                if is_flat and W_const_val is not None:
                    W_v = W_const_val
                else:
                    w_v = eval_kernel_v11(pre_val["src_dt"], t_tr, kn, shp)
                    W_v = solve_W_fast(pre_val, n_i, reg, beta, w_v, scb=scb_val, w_tgt=wt_val)
                    if is_flat:
                        W_const_val = W_v

                W_vg = _upload_W_once(W_v)
                for tname in targets_list:
                    inf_v, seen_v, n_uv = mb["val_targets"][tname]
                    X_all_v = {**X_pos_val[tname], **X_rt_val[tname]}
                    ch_all_v = {**chunks_pos_val[tname], **chunks_rt_val[tname]}
                    vr = eval_queries_fast(
                        W_v, n_i, X_all_v, inf_v["test_target"], seen_csr=(seen_v if eval_msk else None),
                        eval_masked=eval_msk, eval_unmasked=eval_unm, b_q=b_q_use,
                        seen_blocks_pre=seen_blk_val[tname], chunks_pre=ch_all_v, W_gpu_pre=W_vg,
                    )
                    for pl in POS_INF_CURVE_LABELS:
                        v_ev = vr[f"pos|{pl}"][prim_key][1]
                        v_mac = aggregate_macro_by_user(v_ev, inf_v["user_ids"], n_uv) if tname == "Successive" else v_ev
                        sc = float(np.mean(v_mac))
                        if sc > best_tr[tname][0]:
                            best_tr[tname] = (sc, (t_tr, shp, pl))
                        if tname == "First":
                            v_rows_tr.append(v_mac.astype(np.float32))
                            cfg_tr_list.append((t_tr, shp, pl))
                    for qk in X_rt_val[tname].keys():
                        tq_s = qk.split("|")[1]
                        tq_v = None if tq_s == "inf" else float(tq_s)
                        v_ev = vr[qk][prim_key][1]
                        v_mac = aggregate_macro_by_user(v_ev, inf_v["user_ids"], n_uv) if tname == "Successive" else v_ev
                        sc = float(np.mean(v_mac))
                        if sc > best_bo[tname][0]:
                            best_bo[tname] = (sc, (t_tr, shp, tq_v, qk))
                        if tname == "First":
                            v_rows_bo.append(v_mac.astype(np.float32))
                            cfg_bo_list.append((t_tr, shp, tq_v, qk))
                del W_vg
                if not is_flat:
                    del W_v
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            del X_rt_val, chunks_rt_val

        te_jobs = {}
        for tname in targets_list:
            c_tr = best_tr[tname][1]
            c_bo = best_bo[tname][1]
            te_jobs.setdefault((c_tr[0], c_tr[1]), []).append((tname, "train_only", f"pos|{c_tr[2]}", X_pos_te[tname][f"pos|{c_tr[2]}"]))
            te_jobs.setdefault((c_bo[0], c_bo[1]), []).append((tname, "both", c_bo[3], build_X_rt(mb["te_targets"][tname][0], n_i, kn, c_bo[2], c_bo[1])))

        # Pass 2: Single test sweep (N8 First-target full grid + all 3 target winners on the SAME W_t!)
        inf_tf, seen_tf, _ = mb["te_targets"]["First"]
        for shp in shape_list:
            X_rt_te_first = (
                {"rt|inf": build_X_rt(inf_tf, n_i, "Constant", None, None)} if kn == "Constant"
                else {f"rt|{tau_lbl(tq)}": build_X_rt(inf_tf, n_i, kn, tq, shp) for tq in tau_grid}
            )
            X_all_tf = {**X_pos_te["First"], **X_rt_te_first}
            ch_all_tf = {**chunks_pos_te_first, **{k: prebuild_csr_chunks(xsp, b_q_use) for k, xsp in X_rt_te_first.items()}}
            for t_tr in taus_eval:
                is_flat = (kn == "Constant" or t_tr is None)
                if is_flat and W_const_te is not None:
                    W_t = W_const_te
                else:
                    w_t = eval_kernel_v11(pre_te["src_dt"], t_tr, kn, shp)
                    W_t = solve_W_fast(pre_te, n_i, reg, beta, w_t, scb=scb_te, w_tgt=wt_te)
                    if is_flat:
                        W_const_te = W_t

                W_tg = _upload_W_once(W_t)
                tr_f = eval_queries_fast(
                    W_t, n_i, X_all_tf, inf_tf["test_target"], seen_csr=(seen_tf if eval_msk else None),
                    eval_masked=eval_msk, eval_unmasked=eval_unm, b_q=b_q_use,
                    seen_blocks_pre=seen_blk_te["First"], chunks_pre=ch_all_tf, W_gpu_pre=W_tg,
                )
                for pl in POS_INF_CURVE_LABELS:
                    t_rows_tr.append(tr_f[f"pos|{pl}"][prim_key][1].astype(np.float32))
                for qk in X_rt_te_first.keys():
                    t_rows_bo.append(tr_f[qk][prim_key][1].astype(np.float32))

                if (t_tr, shp) in te_jobs:
                    by_t = {}
                    for tname, reg_nm, qk, X_sp in te_jobs[(t_tr, shp)]:
                        by_t.setdefault(tname, []).append((reg_nm, qk, X_sp))
                    for tname, items in by_t.items():
                        inf_t, seen_t, n_ut = mb["te_targets"][tname]
                        if tname == "First":
                            tr_r = {f"{rnm}::{qk}": tr_f[qk] for rnm, qk, _ in items}
                        else:
                            X_sub = {f"{rnm}::{qk}": xsp for rnm, qk, xsp in items}
                            tr_r = eval_queries_fast(
                                W_t, n_i, X_sub, inf_t["test_target"], seen_csr=(seen_t if eval_msk else None),
                                eval_masked=eval_msk, eval_unmasked=eval_unm, b_q=b_q_use,
                                seen_blocks_pre=seen_blk_te[tname], W_gpu_pre=W_tg,
                            )
                        for rnm, qk, _ in items:
                            _, vec_ev, r10_ev = tr_r[f"{rnm}::{qk}"][prim_key]
                            vec_mac = aggregate_macro_by_user(vec_ev, inf_t["user_ids"], n_ut) if tname == "Successive" else vec_ev
                            r10_mac = aggregate_macro_by_user(r10_ev, inf_t["user_ids"], n_ut) if tname == "Successive" else r10_ev
                            test_vecs_macro[tname][rnm][kn] = vec_mac
                            test_vecs_events[tname][rnm][kn] = vec_ev
                            if rnm == "train_only":
                                cfg_w = best_tr[tname][1]
                                res_targets[tname]["train_only"][kn] = {
                                    "tau_train": cfg_w[0], "shape": cfg_w[1], "tau_inf": cfg_w[2],
                                    "val_NDCG@10": round(best_tr[tname][0], 4),
                                    "NDCG@10": round(float(np.mean(vec_mac)), 4),
                                    "Recall@10": round(float(np.mean(r10_mac)), 4),
                                    "micro_NDCG@10": round(float(np.mean(vec_ev)), 4),
                                }
                            else:
                                cfg_w = best_bo[tname][1]
                                res_targets[tname]["both"][kn] = {
                                    "tau_train": cfg_w[0], "shape": cfg_w[1], "tau_q": cfg_w[2],
                                    "val_NDCG@10": round(best_bo[tname][0], 4),
                                    "NDCG@10": round(float(np.mean(vec_mac)), 4),
                                    "Recall@10": round(float(np.mean(r10_mac)), 4),
                                    "micro_NDCG@10": round(float(np.mean(vec_ev)), 4),
                                }
                del W_tg
                if not is_flat:
                    del W_t
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            del X_rt_te_first, X_all_tf, ch_all_tf

        n8_mats["train_only"][kn] = (np.asarray(v_rows_tr, dtype=np.float32), np.asarray(t_rows_tr, dtype=np.float32), cfg_tr_list)
        n8_mats["both"][kn] = (np.asarray(v_rows_bo, dtype=np.float32), np.asarray(t_rows_bo, dtype=np.float32), cfg_bo_list)

    del W_const_val, W_const_te
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Positional-Only across First, Last, Successive (aligned 6x6 grid)
    best_po = {t: (-1.0, None) for t in targets_list}
    for p_tr_lbl, p_tr_val in zip(POS_TR_LABELS, POS_TR_HORIZONS):
        w_pv = np.ones_like(pre_val["src_pos"], dtype=np.float32) if p_tr_val is None else np.exp(-pre_val["src_pos"] / float(p_tr_val)).astype(np.float32)
        W_pv = solve_W_fast(pre_val, n_i, reg, beta, w_pv, scb=scb_val, w_tgt=wt_val)
        W_pvg = _upload_W_once(W_pv)
        for tname in targets_list:
            inf_v, seen_v, n_uv = mb["val_targets"][tname]
            X_pt = {f"pos|{l}": X_pos_val[tname][f"pos|{l}"] for l in POS_INF_TUNE_LABELS}
            ch_pt = {f"pos|{l}": chunks_pos_val[tname][f"pos|{l}"] for l in POS_INF_TUNE_LABELS}
            vr_p = eval_queries_fast(
                W_pv, n_i, X_pt, inf_v["test_target"], seen_csr=(seen_v if eval_msk else None),
                eval_masked=eval_msk, eval_unmasked=eval_unm, b_q=b_q_use,
                seen_blocks_pre=seen_blk_val[tname], chunks_pre=ch_pt, W_gpu_pre=W_pvg,
            )
            for pl in POS_INF_TUNE_LABELS:
                v_ev = vr_p[f"pos|{pl}"][prim_key][1]
                v_mac = aggregate_macro_by_user(v_ev, inf_v["user_ids"], n_uv) if tname == "Successive" else v_ev
                sc = float(np.mean(v_mac))
                if sc > best_po[tname][0]:
                    best_po[tname] = (sc, (p_tr_lbl, pl))
        del W_pvg, W_pv
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    po_jobs = {}
    for tname in targets_list:
        p_tr_lbl, pl = best_po[tname][1]
        po_jobs.setdefault(p_tr_lbl, []).append((tname, pl))
    for p_tr_lbl, items in po_jobs.items():
        p_val = None if p_tr_lbl == "inf" else float(p_tr_lbl)
        w_pt = np.ones_like(pre_te["src_pos"], dtype=np.float32) if p_val is None else np.exp(-pre_te["src_pos"] / p_val).astype(np.float32)
        W_pt = solve_W_fast(pre_te, n_i, reg, beta, w_pt, scb=scb_te, w_tgt=wt_te)
        W_ptg = _upload_W_once(W_pt)
        for tname, pl in items:
            inf_t, seen_t, n_ut = mb["te_targets"][tname]
            tr_p = eval_queries_fast(
                W_pt, n_i, {f"pos|{pl}": X_pos_te[tname][f"pos|{pl}"]}, inf_t["test_target"],
                seen_csr=(seen_t if eval_msk else None), eval_masked=eval_msk, eval_unmasked=eval_unm,
                b_q=b_q_use, seen_blocks_pre=seen_blk_te[tname], W_gpu_pre=W_ptg,
            )
            _, vec_ev, r10_ev = tr_p[f"pos|{pl}"][prim_key]
            vec_mac = aggregate_macro_by_user(vec_ev, inf_t["user_ids"], n_ut) if tname == "Successive" else vec_ev
            r10_mac = aggregate_macro_by_user(r10_ev, inf_t["user_ids"], n_ut) if tname == "Successive" else r10_ev
            test_vecs_macro[tname]["train_only"]["Positional_Only"] = vec_mac
            res_targets[tname]["positional_only"] = {
                "tau_pos_tr": p_tr_lbl, "tau_pos_inf": pl,
                "val_NDCG@10": round(best_po[tname][0], 4),
                "NDCG@10": round(float(np.mean(vec_mac)), 4),
                "Recall@10": round(float(np.mean(r10_mac)), 4),
                "micro_NDCG@10": round(float(np.mean(vec_ev)), 4),
            }
        del W_ptg, W_pt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Compute paired stats + calendar gap buckets per target
    for tname in targets_list:
        inf_t, _, _ = mb["te_targets"][tname]
        res_targets[tname]["stats"] = {
            "train_only_ML_vs_Exp": paired_stats_v11(test_vecs_macro[tname]["train_only"]["ML_Exact"], test_vecs_macro[tname]["train_only"]["Pure_Exp"]),
            "both_ML_vs_Exp": paired_stats_v11(test_vecs_macro[tname]["both"]["ML_Exact"], test_vecs_macro[tname]["both"]["Pure_Exp"]),
            "pos_only_vs_Both_ML": paired_stats_v11(test_vecs_macro[tname]["train_only"]["Positional_Only"], test_vecs_macro[tname]["both"]["ML_Exact"]),
        }
        res_targets[tname]["gap_buckets_train_only"] = _gap_bucket_stats(
            test_vecs_events[tname]["train_only"]["ML_Exact"], test_vecs_events[tname]["train_only"]["Pure_Exp"], inf_t["gaps_days"]
        )
        res_targets[tname]["gap_buckets_both"] = _gap_bucket_stats(
            test_vecs_events[tname]["both"]["ML_Exact"], test_vecs_events[tname]["both"]["Pure_Exp"], inf_t["gaps_days"]
        )
        # Summary LOO vs Target ratio using V11 LOO Exp Train-Only baseline
        loo_step0 = v11_cf_ds["loo_to_gts90_decomposition"]["Pure_Exp"]["Train-Only"]["step0_loo_all"]
        loo_step1 = v11_cf_ds["loo_to_gts90_decomposition"]["Pure_Exp"]["Train-Only"]["step1_loo_cohort"]
        gts_exp_tr = res_targets[tname]["train_only"]["Pure_Exp"]["NDCG@10"]
        res_targets[tname]["loo_comparison_exp_tr"] = {
            "loo_all": loo_step0,
            "loo_cohort": loo_step1,
            "gts90_target": gts_exp_tr,
            "ratio_loo_over_gts": round(loo_step0 / max(gts_exp_tr, 1e-6), 2),
            "drop_total_pp": round(gts_exp_tr - loo_step0, 4),
            "drop_from_cohort_pp": round(gts_exp_tr - loo_step1, 4),
        }

    # Module F (N8): Oracle gap & B=500 bootstrap validation-selection noise on First target
    rng_b = np.random.default_rng(42)
    n_val_f = mb["val_targets"]["First"][2]
    B = 500
    boot_idx = rng_b.integers(0, n_val_f, size=(B, n_val_f))

    n8_out = {}
    for reg_nm in ("train_only", "both"):
        n8_out[reg_nm] = {}
        boot_te_by_kn = {}
        for kn, _ in CORE_3_KERNELS:
            V_mat, T_mat, cfgs = n8_mats[reg_nm][kn]
            v_means = V_mat.mean(axis=1)
            t_means = T_mat.mean(axis=1)
            val_best_i = int(np.argmax(v_means))
            ora_best_i = int(np.argmax(t_means))
            val_sel_te = float(t_means[val_best_i])
            ora_te = float(t_means[ora_best_i])

            # Bootstrap over validation users: pick argmax on each bootstrap draw -> record its test NDCG@10
            boot_te_scores = np.empty(B, dtype=np.float64)
            for b in range(B):
                bm = V_mat[:, boot_idx[b]].mean(axis=1)
                boot_te_scores[b] = t_means[int(np.argmax(bm))]
            boot_te_by_kn[kn] = boot_te_scores
            n8_out[reg_nm][kn] = {
                "n_configs": int(len(cfgs)),
                "val_selected_test": round(val_sel_te, 4),
                "test_oracle": round(ora_te, 4),
                "oracle_gap_pp": round(ora_te - val_sel_te, 4),
                "boot_val_sel_mean": round(float(np.mean(boot_te_scores)), 4),
                "boot_val_sel_sd_pp": round(float(np.std(boot_te_scores, ddof=1)), 4),
                "boot_val_sel_iqr_pp": round(float(np.percentile(boot_te_scores, 75) - np.percentile(boot_te_scores, 25)), 4),
            }
        diff_boot = boot_te_by_kn["ML_Exact"] - boot_te_by_kn["Pure_Exp"]
        n8_out[reg_nm]["ML_minus_Exp_selection_noise"] = {
            "point_diff_pp": res_targets["First"]["stats"][f"{reg_nm}_ML_vs_Exp"]["abs_diff"],
            "oracle_ml_minus_oracle_exp_pp": round(n8_out[reg_nm]["ML_Exact"]["test_oracle"] - n8_out[reg_nm]["Pure_Exp"]["test_oracle"], 4),
            "boot_diff_mean_pp": round(float(np.mean(diff_boot)), 4),
            "boot_diff_sd_pp": round(float(np.std(diff_boot, ddof=1)), 4),
            "boot_diff_ci95": [round(float(np.percentile(diff_boot, 2.5)), 4), round(float(np.percentile(diff_boot, 97.5)), 4)],
        }

    print(
        f"  [Mod A+F {ds_name:14s}] First d(Tr/Bo)={res_targets['First']['stats']['train_only_ML_vs_Exp']['abs_diff']:+.3f}/{res_targets['First']['stats']['both_ML_vs_Exp']['abs_diff']:+.3f} | "
        f"Last d={res_targets['Last']['stats']['train_only_ML_vs_Exp']['abs_diff']:+.3f}/{res_targets['Last']['stats']['both_ML_vs_Exp']['abs_diff']:+.3f} | "
        f"Succ d={res_targets['Successive']['stats']['train_only_ML_vs_Exp']['abs_diff']:+.3f}/{res_targets['Successive']['stats']['both_ML_vs_Exp']['abs_diff']:+.3f} | "
        f"N8 OraGap(Exp Tr)={n8_out['train_only']['Pure_Exp']['oracle_gap_pp']:+.3f} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return res_targets, n8_out


# ============================================================================
# Module B (N4): Empirical Kernel Weight Similarity & Top-10 List Overlap
# ============================================================================
def run_module_B_weight_sim(ds_name, seqs, n_i, base_cfg, v11_cf_ds):
    reg, beta, win_days = float(base_cfg["reg_weight"]), float(base_cfg["beta"]), float(base_cfg["window_days"])
    eval_unm = ds_name in UNMASKED_PRIMARY
    val_b, te_b, _, _, _ = build_split_bundle_v11(seqs, "GTS_90")
    pre_te, inf_te = prepare_bundle_arrays(te_b, win_days, max_seq_len=50)
    seen_te = build_seen_csr(inf_te, n_i) if not eval_unm else None

    def _w_metrics(w_ml, w_exp):
        w1 = np.asarray(w_ml, dtype=np.float64)
        w2 = np.asarray(w_exp, dtype=np.float64)
        diff = np.abs(w1 - w2)
        w1n = w1 / max(float(np.mean(w1)), 1e-12)
        w2n = w2 / max(float(np.mean(w2)), 1e-12)
        diff_n = np.abs(w1n - w2n)
        cos = float(np.dot(w1, w2) / max(np.linalg.norm(w1) * np.linalg.norm(w2), 1e-12))
        if np.std(w1) < 1e-12 and np.std(w2) < 1e-12:
            pr, sr = 1.0, 1.0
        elif np.std(w1) < 1e-12 or np.std(w2) < 1e-12:
            pr, sr = 0.0, 0.0
        else:
            pr = float(pearsonr(w1, w2)[0])
            sr = float(spearmanr(w1, w2)[0])
        return {
            "n_lags": int(len(w1)),
            "pearson_r": round(pr, 4),
            "spearman_rho": round(sr, 4),
            "cosine_sim": round(cos, 6),
            "raw_mae": round(float(np.mean(diff)), 4),
            "raw_p95_abs": round(float(np.percentile(diff, 95)), 4),
            "raw_max_abs": round(float(np.max(diff)), 4),
            "norm_mae": round(float(np.mean(diff_n)), 4),
        }

    out_b = {}
    for reg_nm, inf_mode in (("train_only", "Train-Only"), ("both", "Both")):
        ce = v11_cf_ds[reg_nm]["Pure_Exp"]
        cm = v11_cf_ds[reg_nm]["ML_Exact"]
        w_tr_e = eval_kernel_v11(pre_te["src_dt"], ce["tau_train"], "Pure_Exp", None)
        w_tr_m = eval_kernel_v11(pre_te["src_dt"], cm["tau_train"], "ML_Exact", cm["shape"])
        tr_sim = _w_metrics(w_tr_m, w_tr_e)

        if inf_mode == "Both":
            w_q_e = eval_kernel_v11(inf_te["inf_dt"], ce["tau_q"], "Pure_Exp", None)
            w_q_m = eval_kernel_v11(inf_te["inf_dt"], cm["tau_q"], "ML_Exact", cm["shape"])
            inf_sim = _w_metrics(w_q_m, w_q_e)
            tq_e, tq_m = ce["tau_q"], cm["tau_q"]
        else:
            inf_sim = None
            tq_e, tq_m = ce["tau_inf"], cm["tau_inf"]

        # Exact Top-10 prediction overlap
        top_e, _ = get_top10_and_vec(pre_te, inf_te, n_i, reg, beta, "Pure_Exp", ce["tau_train"], None, inf_mode, tq_e, eval_unm, seen_csr=seen_te)
        top_m, _ = get_top10_and_vec(pre_te, inf_te, n_i, reg, beta, "ML_Exact", cm["tau_train"], cm["shape"], inf_mode, tq_m, eval_unm, seen_csr=seen_te)
        n_u = top_e.shape[0]
        jacc = np.zeros(n_u, dtype=np.float64)
        for u in range(n_u):
            s1 = set(top_e[u].tolist())
            s2 = set(top_m[u].tolist())
            jacc[u] = len(s1 & s2) / max(len(s1 | s2), 1)
        r1_match = float(np.mean(top_e[:, 0] == top_m[:, 0]) * 100.0)
        out_b[reg_nm] = {
            "exp_cfg": {"tau_train": ce["tau_train"], "tau_inf_or_q": tq_e},
            "ml_cfg": {"tau_train": cm["tau_train"], "shape": cm["shape"], "tau_inf_or_q": tq_m},
            "train_weight_similarity": tr_sim,
            "inf_weight_similarity": inf_sim,
            "top10_mean_jaccard": round(float(np.mean(jacc)), 4),
            "top1_exact_match_pct": round(r1_match, 2),
        }
    print(
        f"  [Mod B {ds_name:14s}] Tr cos={out_b['train_only']['train_weight_similarity']['cosine_sim']:.4f} "
        f"Jacc@10={out_b['train_only']['top10_mean_jaccard']:.3f} | "
        f"Bo Jacc@10={out_b['both']['top10_mean_jaccard']:.3f} Top1={out_b['both']['top1_exact_match_pct']:.1f}%",
        flush=True,
    )
    return out_b


# ============================================================================
# Module C (N5): Joint Validation Selection Over L_max in {20, 50, 200, Full}
# ============================================================================
def run_module_C_lmax_val(ds_name, seqs, n_i, base_cfg, v11_lmax_ds, v11_cf_ds):
    """Compute validation NDCG@10 of each L_max winner to select joint L_max* cleanly."""
    reg, beta, win_days = float(base_cfg["reg_weight"]), float(base_cfg["beta"]), float(base_cfg["window_days"])
    eval_unm = ds_name in UNMASKED_PRIMARY
    eval_msk = not eval_unm
    prim_key = "unmasked" if eval_unm else "masked"

    val_b, _, _, _, _ = build_split_bundle_v11(seqs, "GTS_90")
    tc_val = compute_causal_trend_counts(val_b["train_seqs"], window_days=win_days)
    use_gpu_scatter = (torch.cuda.is_available() and n_i <= 8500)
    max_cr = (2000 if n_i <= 4500 else 1000) if use_gpu_scatter else None
    sd_buf = torch.zeros((max_cr, n_i), device="cuda", dtype=torch.float32) if use_gpu_scatter else None

    val_by_L = {}
    for L_key in ("20", "50", "200", "Full"):
        L_val = None if L_key == "Full" else int(L_key)
        rec_L = v11_lmax_ds["by_Lmax"][L_key]
        if L_key == "50":
            val_by_L["50"] = {
                "train_only": {kn: {"val_NDCG@10": v11_cf_ds["train_only"][kn]["val_NDCG@10"], "test_NDCG@10": v11_cf_ds["train_only"][kn]["NDCG@10"]} for kn in ("Constant", "Pure_Exp", "ML_Exact")},
                "both": {kn: {"val_NDCG@10": v11_cf_ds["both"][kn]["val_NDCG@10"], "test_NDCG@10": v11_cf_ds["both"][kn]["NDCG@10"]} for kn in ("Constant", "Pure_Exp", "ML_Exact")},
                "positional_only": {"val_NDCG@10": v11_cf_ds["positional_only"]["val_NDCG@10"], "test_NDCG@10": v11_cf_ds["positional_only"]["NDCG@10"]},
            }
            continue
        if L_key in ("200", "Full") and v11_lmax_ds["max_observed_prefix"] <= 50 and "50" in val_by_L:
            val_by_L[L_key] = val_by_L["50"]
            continue
        inf_v = prepare_inf_only(val_b["eval_seqs"], max_seq_len=L_val)
        seen_v = build_seen_csr(inf_v, n_i) if eval_msk else None
        chunks_v = prebuild_edge_chunks(val_b["train_seqs"], tc_val, L_val, beta, max_chunk_rows=max_cr, max_chunk_edges=3_500_000 if use_gpu_scatter else 8_000_000)

        v_scores = {"train_only": {}, "both": {}}
        W_cache_L = {}
        for reg_nm in ("train_only", "both"):
            for kn in ("Constant", "Pure_Exp", "ML_Exact"):
                c = rec_L[reg_nm][kn]
                t_tr, shp = c["tau_train"], c["shape"]
                ckey = ("Constant", None, None) if (kn == "Constant" or t_tr is None) else (kn, t_tr, shp)
                if ckey not in W_cache_L:
                    W_cache_L[ckey] = solve_W_from_chunks(chunks_v, n_i, reg, beta, kn, t_tr, shp, is_pos=False, sd_buf=sd_buf)
                W_h = W_cache_L[ckey]
                if reg_nm == "train_only":
                    ti = None if c["tau_inf"] in (None, "inf") else float(c["tau_inf"])
                    X_q = {"q": build_X_pos(inf_v, n_i, ti)}
                else:
                    X_q = {"q": build_X_rt(inf_v, n_i, kn, c["tau_q"], shp)}
                r = eval_queries_fast(W_h, n_i, X_q, inf_v["test_target"], seen_csr=seen_v, eval_masked=eval_msk, eval_unmasked=eval_unm)
                v_scores[reg_nm][kn] = {"val_NDCG@10": r["q"][prim_key][0]["NDCG@10"], "test_NDCG@10": c["NDCG@10"]}
        del W_cache_L
        po = rec_L["positional_only"]
        p_tr_v = None if po["tau_pos_tr"] in (None, "inf") else float(po["tau_pos_tr"])
        p_inf_v = None if po["tau_pos_inf"] in (None, "inf") else float(po["tau_pos_inf"])
        W_hp = solve_W_from_chunks(chunks_v, n_i, reg, beta, "Constant", p_tr_v, None, is_pos=True, sd_buf=sd_buf)
        rp = eval_queries_fast(W_hp, n_i, {"q": build_X_pos(inf_v, n_i, p_inf_v)}, inf_v["test_target"], seen_csr=seen_v, eval_masked=eval_msk, eval_unmasked=eval_unm)
        v_scores["positional_only"] = {"val_NDCG@10": rp["q"][prim_key][0]["NDCG@10"], "test_NDCG@10": po["NDCG@10"]}
        del W_hp, chunks_v, inf_v, seen_v
        val_by_L[L_key] = v_scores
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del sd_buf
    # Pick validation-optimal L_max* per model
    joint_best = {"train_only": {}, "both": {}}
    for reg_nm in ("train_only", "both"):
        for kn in ("Constant", "Pure_Exp", "ML_Exact"):
            best_L = max(("20", "50", "200", "Full"), key=lambda L: val_by_L[L][reg_nm][kn]["val_NDCG@10"])
            joint_best[reg_nm][kn] = {"best_Lmax": best_L, **val_by_L[best_L][reg_nm][kn]}
    best_L_po = max(("20", "50", "200", "Full"), key=lambda L: val_by_L[L]["positional_only"]["val_NDCG@10"])
    joint_best["positional_only"] = {"best_Lmax": best_L_po, **val_by_L[best_L_po]["positional_only"]}
    joint_best["ML_minus_Exp_tr_joint_pp"] = round(joint_best["train_only"]["ML_Exact"]["test_NDCG@10"] - joint_best["train_only"]["Pure_Exp"]["test_NDCG@10"], 4)
    joint_best["ML_minus_Exp_bo_joint_pp"] = round(joint_best["both"]["ML_Exact"]["test_NDCG@10"] - joint_best["both"]["Pure_Exp"]["test_NDCG@10"], 4)
    print(
        f"  [Mod C {ds_name:14s}] Joint L*: ExpBo={joint_best['both']['Pure_Exp']['best_Lmax']}({joint_best['both']['Pure_Exp']['test_NDCG@10']:.2f}) "
        f"MLBo={joint_best['both']['ML_Exact']['best_Lmax']}({joint_best['both']['ML_Exact']['test_NDCG@10']:.2f}) "
        f"d={joint_best['ML_minus_Exp_bo_joint_pp']:+.2f} | Pos={joint_best['positional_only']['best_Lmax']}({joint_best['positional_only']['test_NDCG@10']:.2f})",
        flush=True,
    )
    return {"val_by_Lmax": val_by_L, "joint_selected": joint_best}


# ============================================================================
# Module D (N6): Same-Timestamp Tie-Order Sensitivity
# ============================================================================
def permute_same_ts(seqs, mode="item_id_asc", seed=101):
    rng = np.random.default_rng(seed) if mode == "random" else None
    out = []
    for s in seqs:
        ns = []
        i = 0
        n = len(s)
        while i < n:
            j = i + 1
            while j < n and s[j][0] == s[i][0]:
                j += 1
            block = list(s[i:j])
            if len(block) > 1:
                if mode == "item_id_asc":
                    block.sort(key=lambda x: x[1])
                elif mode == "random":
                    idx = rng.permutation(len(block))
                    block = [block[k] for k in idx]
            ns.extend(block)
            i = j
        out.append(ns)
    return out


def run_module_D_ties(ds_name, seqs, n_i, base_cfg, v11_cf_ds):
    reg, beta, win_days = float(base_cfg["reg_weight"]), float(base_cfg["beta"]), float(base_cfg["window_days"])
    tau_grid = TAU_GRID_6[ds_name]
    orders = [("item_id_asc", "item_id_asc", 0), ("rand_101", "random", 101), ("rand_202", "random", 202), ("rand_303", "random", 303)]
    res_ord = {
        "orig": {
            "tr_Exp": v11_cf_ds["train_only"]["Pure_Exp"]["NDCG@10"],
            "tr_ML": v11_cf_ds["train_only"]["ML_Exact"]["NDCG@10"],
            "tr_diff": round(v11_cf_ds["train_only"]["ML_Exact"]["NDCG@10"] - v11_cf_ds["train_only"]["Pure_Exp"]["NDCG@10"], 4),
            "bo_Exp": v11_cf_ds["both"]["Pure_Exp"]["NDCG@10"],
            "bo_ML": v11_cf_ds["both"]["ML_Exact"]["NDCG@10"],
            "bo_diff": round(v11_cf_ds["both"]["ML_Exact"]["NDCG@10"] - v11_cf_ds["both"]["Pure_Exp"]["NDCG@10"], 4),
            "Pos_Only": v11_cf_ds["positional_only"]["NDCG@10"],
            "Pos_minus_BothML": round(v11_cf_ds["positional_only"]["NDCG@10"] - v11_cf_ds["both"]["ML_Exact"]["NDCG@10"], 4),
        }
    }

    for oname, omode, oseed in orders:
        s_use = permute_same_ts(seqs, mode=omode, seed=oseed)
        val_b, te_b, _, _, _ = build_split_bundle_v11(s_use, "GTS_90")
        pre_val, inf_val = prepare_bundle_arrays(val_b, win_days, max_seq_len=50)
        pre_te, inf_te = prepare_bundle_arrays(te_b, win_days, max_seq_len=50)
        seen_val = build_seen_csr(inf_val, n_i)
        seen_te = build_seen_csr(inf_te, n_i)
        scb_v = np.power(pre_val["src_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None
        wt_v = np.power(pre_val["tgt_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None
        scb_t = np.power(pre_te["src_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None
        wt_t = np.power(pre_te["tgt_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None

        b_qd = 2048 if n_i <= 14000 else 1500
        seen_v_blk = prebuild_seen_blocks(seen_val, inf_val["n_users"], b_qd)
        seen_t_blk = prebuild_seen_blocks(seen_te, inf_te["n_users"], b_qd)
        X_pos_v = {f"pos|{l}": build_X_pos(inf_val, n_i, ti) for l, ti in zip(POS_INF_CURVE_LABELS, POS_INF_CURVE_HORIZONS)}
        X_pos_t = {f"pos|{l}": build_X_pos(inf_te, n_i, ti) for l, ti in zip(POS_INF_CURVE_LABELS, POS_INF_CURVE_HORIZONS)}
        ch_pos_v = {k: prebuild_csr_chunks(xsp, b_qd) for k, xsp in X_pos_v.items()}

        W_cv, W_ct = None, None
        kn_out = {"train_only": {}, "both": {}}
        vecs = {"train_only": {}, "both": {}}
        for kn, shape_list in [("Pure_Exp", [None]), ("ML_Exact", [0.30, 0.55, 0.80])]:
            b_tr, b_bo = (-1.0, None), (-1.0, None)
            for shp in shape_list:
                X_rt_v = {f"rt|{tau_lbl(tq)}": build_X_rt(inf_val, n_i, kn, tq, shp) for tq in tau_grid}
                X_all_v = {**X_pos_v, **X_rt_v}
                ch_all_v = {**ch_pos_v, **{k: prebuild_csr_chunks(xsp, b_qd) for k, xsp in X_rt_v.items()}}
                for t_tr in tau_grid:
                    is_flat = (t_tr is None)
                    if is_flat and W_cv is not None:
                        W_v = W_cv
                    else:
                        W_v = solve_W_fast(pre_val, n_i, reg, beta, eval_kernel_v11(pre_val["src_dt"], t_tr, kn, shp), scb=scb_v, w_tgt=wt_v)
                        if is_flat:
                            W_cv = W_v
                    vr = eval_queries_fast(W_v, n_i, X_all_v, inf_val["test_target"], seen_csr=seen_val, eval_masked=True, eval_unmasked=False, b_q=b_qd, seen_blocks_pre=seen_v_blk, chunks_pre=ch_all_v)
                    for pl in POS_INF_CURVE_LABELS:
                        sc = vr[f"pos|{pl}"]["masked"][0]["NDCG@10"]
                        if sc > b_tr[0]:
                            b_tr = (sc, (t_tr, shp, pl))
                    for qk in X_rt_v.keys():
                        tqs = qk.split("|")[1]
                        tqv = None if tqs == "inf" else float(tqs)
                        sc = vr[qk]["masked"][0]["NDCG@10"]
                        if sc > b_bo[0]:
                            b_bo = (sc, (t_tr, shp, tqv, qk))
                    if not is_flat:
                        del W_v
            for rnm, cfg in (("train_only", b_tr[1]), ("both", b_bo[1])):
                t_tr, shp = cfg[0], cfg[1]
                is_flat = (t_tr is None)
                if is_flat and W_ct is not None:
                    W_t = W_ct
                else:
                    W_t = solve_W_fast(pre_te, n_i, reg, beta, eval_kernel_v11(pre_te["src_dt"], t_tr, kn, shp), scb=scb_t, w_tgt=wt_t)
                    if is_flat:
                        W_ct = W_t
                X_q = {"q": X_pos_t[f"pos|{cfg[2]}"]} if rnm == "train_only" else {"q": build_X_rt(inf_te, n_i, kn, cfg[2], shp)}
                tr = eval_queries_fast(W_t, n_i, X_q, inf_te["test_target"], seen_csr=seen_te, eval_masked=True, eval_unmasked=False, b_q=b_qd, seen_blocks_pre=seen_t_blk)
                kn_out[rnm][kn] = tr["q"]["masked"][0]["NDCG@10"]
                vecs[rnm][kn] = tr["q"]["masked"][1]
                if not is_flat:
                    del W_t

        # Positional-Only (reuses W_cv / W_ct when tau_pos_tr == inf!)
        b_po = (-1.0, None)
        X_pt_v = {f"pos|{l}": X_pos_v[f"pos|{l}"] for l in POS_INF_TUNE_LABELS}
        ch_pt_v = {f"pos|{l}": ch_pos_v[f"pos|{l}"] for l in POS_INF_TUNE_LABELS}
        for pl_tr, pv_tr in zip(POS_TR_LABELS, POS_TR_HORIZONS):
            if pv_tr is None and W_cv is not None:
                W_pv = W_cv
            else:
                wpv = np.ones_like(pre_val["src_pos"], dtype=np.float32) if pv_tr is None else np.exp(-pre_val["src_pos"] / float(pv_tr)).astype(np.float32)
                W_pv = solve_W_fast(pre_val, n_i, reg, beta, wpv, scb=scb_v, w_tgt=wt_v)
            vrp = eval_queries_fast(W_pv, n_i, X_pt_v, inf_val["test_target"], seen_csr=seen_val, eval_masked=True, eval_unmasked=False, b_q=b_qd, seen_blocks_pre=seen_v_blk, chunks_pre=ch_pt_v)
            for pl in POS_INF_TUNE_LABELS:
                sc = vrp[f"pos|{pl}"]["masked"][0]["NDCG@10"]
                if sc > b_po[0]:
                    b_po = (sc, (pl_tr, pl))
            if pv_tr is not None:
                del W_pv
        pv_te = None if b_po[1][0] == "inf" else float(b_po[1][0])
        if pv_te is None and W_ct is not None:
            W_pt = W_ct
        else:
            wpt = np.ones_like(pre_te["src_pos"], dtype=np.float32) if pv_te is None else np.exp(-pre_te["src_pos"] / pv_te).astype(np.float32)
            W_pt = solve_W_fast(pre_te, n_i, reg, beta, wpt, scb=scb_t, w_tgt=wt_t)
        trp = eval_queries_fast(W_pt, n_i, {"q": X_pos_t[f"pos|{b_po[1][1]}"]}, inf_te["test_target"], seen_csr=seen_te, eval_masked=True, eval_unmasked=False, b_q=b_qd, seen_blocks_pre=seen_t_blk)
        if pv_te is not None:
            del W_pt
        del W_cv, W_ct
        po_n10 = trp["q"]["masked"][0]["NDCG@10"]
        res_ord[oname] = {
            "tr_Exp": kn_out["train_only"]["Pure_Exp"],
            "tr_ML": kn_out["train_only"]["ML_Exact"],
            "tr_diff": round(kn_out["train_only"]["ML_Exact"] - kn_out["train_only"]["Pure_Exp"], 4),
            "bo_Exp": kn_out["both"]["Pure_Exp"],
            "bo_ML": kn_out["both"]["ML_Exact"],
            "bo_diff": round(kn_out["both"]["ML_Exact"] - kn_out["both"]["Pure_Exp"], 4),
            "Pos_Only": po_n10,
            "Pos_minus_BothML": round(po_n10 - kn_out["both"]["ML_Exact"], 4),
        }
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rands = [res_ord[k] for k in ("rand_101", "rand_202", "rand_303")]
    summary = {
        "rand_tr_diff_mean": round(float(np.mean([r["tr_diff"] for r in rands])), 4),
        "rand_tr_diff_sd": round(float(np.std([r["tr_diff"] for r in rands], ddof=1)), 4),
        "rand_bo_diff_mean": round(float(np.mean([r["bo_diff"] for r in rands])), 4),
        "rand_bo_diff_sd": round(float(np.std([r["bo_diff"] for r in rands], ddof=1)), 4),
        "rand_Pos_Only_mean": round(float(np.mean([r["Pos_Only"] for r in rands])), 4),
        "rand_BothML_mean": round(float(np.mean([r["bo_ML"] for r in rands])), 4),
        "rand_Pos_minus_BothML_mean": round(float(np.mean([r["Pos_minus_BothML"] for r in rands])), 4),
    }
    print(
        f"  [Mod D Ties {ds_name:14s}] orig BoDiff={res_ord['orig']['bo_diff']:+.3f} | "
        f"itemAsc={res_ord['item_id_asc']['bo_diff']:+.3f} | rand={summary['rand_bo_diff_mean']:+.3f}+/-{summary['rand_bo_diff_sd']:.3f} | "
        f"Pos-ML orig={res_ord['orig']['Pos_minus_BothML']:+.3f} rand={summary['rand_Pos_minus_BothML_mean']:+.3f}",
        flush=True,
    )
    return {"by_order": res_ord, "summary": summary}


# ============================================================================
# Module E (N7): Exact 2^3 Factorial & Shapley Decomposition (LOO -> GTS_90)
# ============================================================================
def run_module_E_shapley(ds_name, seqs, n_i, base_cfg, v11_cf_ds, v11_loo_ds):
    """
    On the GTS_90 user cohort (exact Step 1 -> exact Step 4), evaluates all 2^3 = 8 combinations of:
      G (Target/Prefix): 0 = LOO/Last (s[:-1] -> s[-1], short gap), 1 = GTS_90 First (h_t -> f_t[0])
      L (Future Train Leakage):
        0 = Full Cross-User Future Leakage:
            - For G=0: exact LOO training (all users s[:-1]; zero self-target leak on s[-1])
            - For G=1: 5-fold cross-user future leakage (held-out fold keeps <=T90 so zero
              self-target leak on f_t[0]; remaining 80% of active users + all non-GTS users keep s[:-1] incl >T90!)
        1 = Strictly Causal Training (all users <= T_90)
      K (Cold-Target Filter): 0 = Warm targets (seen in <= T_90), 1 = All GTS cohort targets
    Exact endpoint identities:
      f(G=0, L=0, K=1) == Step 1 (LOO evaluated on GTS_90 user cohort)
      f(G=0, L=1, K=1) == GTS_90 Last target (Causal <= T_90 train, s[:-1] -> s[-1])
      f(G=1, L=1, K=1) == Step 4 (GTS_90 First target, Causal <= T_90 train)
    """
    reg, beta, win_days = float(base_cfg["reg_weight"]), float(base_cfg["beta"]), float(base_cfg["window_days"])
    eval_unm = ds_name in UNMASKED_PRIMARY
    eval_msk = not eval_unm
    prim_key = "unmasked" if eval_unm else "masked"

    val_b, te_b, meta, warm_mask_gts, gts_user_indices = build_split_bundle_v11(seqs, "GTS_90")
    t_cut = meta["t_cut"]
    trained_items_causal = set(x[1] for seq in te_b["train_seqs"] for x in seq[:-1])

    eval_G0 = [seqs[u] for u in gts_user_indices]  # LOO / Last queries on GTS cohort
    eval_G1 = list(te_b["eval_seqs"])              # GTS_90 First queries on GTS cohort
    warm_G0 = np.array([s[-1][1] in trained_items_causal for s in eval_G0], dtype=bool)
    warm_G1 = warm_mask_gts

    # L=0 full LOO training (for G=0) & L=1 causal <=T90 training (for G=0 and G=1)
    pre_LOO, _ = prepare_bundle_arrays({"train_seqs": list(seqs), "eval_seqs": eval_G1[:1]}, win_days, max_seq_len=50)
    pre_L1, _ = prepare_bundle_arrays({"train_seqs": te_b["train_seqs"], "eval_seqs": eval_G1[:1]}, win_days, max_seq_len=50)
    scb_loo = np.power(pre_LOO["src_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None
    wt_loo = np.power(pre_LOO["tgt_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None
    scb_1 = np.power(pre_L1["src_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None
    wt_1 = np.power(pre_L1["tgt_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None

    inf_G0 = prepare_inf_only(eval_G0, max_seq_len=50)
    inf_G1 = prepare_inf_only(eval_G1, max_seq_len=50)
    seen_G0 = build_seen_csr(inf_G0, n_i) if eval_msk else None
    seen_G1 = build_seen_csr(inf_G1, n_i) if eval_msk else None

    # 5-fold cross-user future leakage splits for (G=1, L=0)
    n_gts = len(gts_user_indices)
    n_folds = 5
    fold_ids = np.arange(n_gts) % n_folds
    fold_pre_bundles = []
    for fk in range(n_folds):
        held_local = np.where(fold_ids == fk)[0]
        held_global = {gts_user_indices[i] for i in held_local}
        tr_fk = []
        for u_idx, s in enumerate(seqs):
            if u_idx in held_global:
                ht = [x for x in s if x[0] <= t_cut]
                if len(ht) >= 2:
                    tr_fk.append(ht + [(t_cut + 1.0, -1)])
            else:
                if len(s) >= 3:
                    tr_fk.append(s)
        ev_fk = [eval_G1[i] for i in held_local]
        pre_fk, _ = prepare_bundle_arrays({"train_seqs": tr_fk, "eval_seqs": ev_fk[:1]}, win_days, max_seq_len=50)
        inf_fk = prepare_inf_only(ev_fk, max_seq_len=50)
        seen_fk = build_seen_csr(inf_fk, n_i) if eval_msk else None
        fold_pre_bundles.append((held_local, pre_fk, inf_fk, seen_fk))

    out_e = {}
    for kn in ("Pure_Exp", "ML_Exact"):
        c_gts = v11_cf_ds["train_only"][kn]
        c_loo = v11_loo_ds["train_only"][kn]
        # Use GTS_90 config uniformly across the 8 factorial cells so only (G, L, K) vary!
        t_tr, shp = c_gts["tau_train"], c_gts["shape"]
        ti = None if c_gts["tau_inf"] in (None, "inf") else float(c_gts["tau_inf"])
        X_G0 = {"q": build_X_pos(inf_G0, n_i, ti)}
        X_G1 = {"q": build_X_pos(inf_G1, n_i, ti)}

        # (G=0, L=0): Full LOO training on LOO/Last queries
        W_loo = solve_W_fast(pre_LOO, n_i, reg, beta, eval_kernel_v11(pre_LOO["src_dt"], t_tr, kn, shp), scb=scb_loo, w_tgt=wt_loo)
        v_00 = eval_queries_fast(W_loo, n_i, X_G0, inf_G0["test_target"], seen_csr=seen_G0, eval_masked=eval_msk, eval_unmasked=eval_unm)["q"][prim_key][1]
        del W_loo

        # (G=0, L=1) and (G=1, L=1): Causal <=T90 training
        W_L1 = solve_W_fast(pre_L1, n_i, reg, beta, eval_kernel_v11(pre_L1["src_dt"], t_tr, kn, shp), scb=scb_1, w_tgt=wt_1)
        v_01 = eval_queries_fast(W_L1, n_i, X_G0, inf_G0["test_target"], seen_csr=seen_G0, eval_masked=eval_msk, eval_unmasked=eval_unm)["q"][prim_key][1]
        v_11 = eval_queries_fast(W_L1, n_i, X_G1, inf_G1["test_target"], seen_csr=seen_G1, eval_masked=eval_msk, eval_unmasked=eval_unm)["q"][prim_key][1]
        del W_L1

        # (G=1, L=0): 5-fold true cross-user future leakage on First queries (zero self-target leak!)
        v_10 = np.zeros(n_gts, dtype=np.float64)
        for held_local, pre_fk, inf_fk, seen_fk in fold_pre_bundles:
            scb_fk = np.power(pre_fk["src_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None
            wt_fk = np.power(pre_fk["tgt_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None
            W_fk = solve_W_fast(pre_fk, n_i, reg, beta, eval_kernel_v11(pre_fk["src_dt"], t_tr, kn, shp), scb=scb_fk, w_tgt=wt_fk)
            X_fk = {"q": build_X_pos(inf_fk, n_i, ti)}
            v_fk = eval_queries_fast(W_fk, n_i, X_fk, inf_fk["test_target"], seen_csr=seen_fk, eval_masked=eval_msk, eval_unmasked=eval_unm)["q"][prim_key][1]
            v_10[held_local] = v_fk
            del W_fk

        f = {
            (0, 0, 0): float(np.mean(v_00[warm_G0])),
            (0, 0, 1): float(np.mean(v_00)),
            (0, 1, 0): float(np.mean(v_01[warm_G0])),
            (0, 1, 1): float(np.mean(v_01)),
            (1, 0, 0): float(np.mean(v_10[warm_G1])),
            (1, 0, 1): float(np.mean(v_10)),
            (1, 1, 0): float(np.mean(v_11[warm_G1])),
            (1, 1, 1): float(np.mean(v_11)),
        }

        # Exact 2-factor Shapley on ALL GTS cohort users: (G=Target/Prefix, L=Future Train Leakage)
        # Decomposes exact f(1,1,1) - f(0,0,1) with zero residual!
        sh2_G = 0.5 * (f[(1, 0, 1)] - f[(0, 0, 1)]) + 0.5 * (f[(1, 1, 1)] - f[(0, 1, 1)])
        sh2_L = 0.5 * (f[(0, 1, 1)] - f[(0, 0, 1)]) + 0.5 * (f[(1, 1, 1)] - f[(1, 0, 1)])
        assert abs((sh2_G + sh2_L) - (f[(1, 1, 1)] - f[(0, 0, 1)])) < 1e-6

        # Exact 3-factor Shapley from f(0,0,0) -> f(1,1,1)
        phi_G = (
            (1.0 / 3.0) * (f[(1, 0, 0)] - f[(0, 0, 0)])
            + (1.0 / 6.0) * (f[(1, 1, 0)] - f[(0, 1, 0)])
            + (1.0 / 6.0) * (f[(1, 0, 1)] - f[(0, 0, 1)])
            + (1.0 / 3.0) * (f[(1, 1, 1)] - f[(0, 1, 1)])
        )
        phi_L = (
            (1.0 / 3.0) * (f[(0, 1, 0)] - f[(0, 0, 0)])
            + (1.0 / 6.0) * (f[(1, 1, 0)] - f[(1, 0, 0)])
            + (1.0 / 6.0) * (f[(0, 1, 1)] - f[(0, 0, 1)])
            + (1.0 / 3.0) * (f[(1, 1, 1)] - f[(1, 0, 1)])
        )
        phi_K = (
            (1.0 / 3.0) * (f[(0, 0, 1)] - f[(0, 0, 0)])
            + (1.0 / 6.0) * (f[(1, 0, 1)] - f[(1, 0, 0)])
            + (1.0 / 6.0) * (f[(0, 1, 1)] - f[(0, 1, 0)])
            + (1.0 / 3.0) * (f[(1, 1, 1)] - f[(1, 1, 0)])
        )
        assert abs((phi_G + phi_L + phi_K) - (f[(1, 1, 1)] - f[(0, 0, 0)])) < 1e-6

        d_v11 = v11_cf_ds["loo_to_gts90_decomposition"][kn]["Train-Only"]
        out_e[kn] = {
            "v11_step0_loo_all": d_v11["step0_loo_all"],
            "v11_step1_loo_cohort": d_v11["step1_loo_cohort"],
            "v11_delta_cohort": d_v11["delta_cohort"],
            "loo_cfg_vs_gts_cfg_step1_shift": round(f[(0, 0, 1)] - d_v11["step1_loo_cohort"], 4),
            "factorial_8": {f"G{g}_L{l}_K{k}": round(val, 4) for (g, l, k), val in f.items()},
            "order_A_Gap_Leak_Cold": {
                "delta_target_gap": round(f[(1, 0, 0)] - f[(0, 0, 1)], 4),
                "delta_cross_leak": round(f[(1, 1, 0)] - f[(1, 0, 0)], 4),
                "delta_cold_turnover": round(f[(1, 1, 1)] - f[(1, 1, 0)], 4),
            },
            "order_B_Leak_Gap_All": {
                "delta_future_leak_all": round(f[(0, 1, 1)] - f[(0, 0, 1)], 4),
                "delta_target_gap_all": round(f[(1, 1, 1)] - f[(0, 1, 1)], 4),
            },
            "order_C_Gap_Leak_All": {
                "delta_target_gap_all": round(f[(1, 0, 1)] - f[(0, 0, 1)], 4),
                "delta_future_leak_all": round(f[(1, 1, 1)] - f[(1, 0, 1)], 4),
            },
            "shapley_2factor_all_users": {
                "target_gap_shift": round(sh2_G, 4),
                "future_train_leakage": round(sh2_L, 4),
                "sum_check": round(sh2_G + sh2_L, 4),
                "causal_cold_turnover_subcomponent": round(f[(1, 1, 1)] - f[(1, 1, 0)], 4),
            },
            "shapley_3factor_from_warm": {
                "target_gap": round(phi_G, 4),
                "future_train_leakage": round(phi_L, 4),
                "cold_turnover": round(phi_K, 4),
                "sum_check": round(phi_G + phi_L + phi_K, 4),
            },
        }

    sh2 = out_e["Pure_Exp"]["shapley_2factor_all_users"]
    oa = out_e["Pure_Exp"]["order_A_Gap_Leak_Cold"]
    ob = out_e["Pure_Exp"]["order_B_Leak_Gap_All"]
    print(
        f"  [Mod E Shapley {ds_name:14s}] 2F-Shapley(Gap={sh2['target_gap_shift']:+.2f}, FutLeak={sh2['future_train_leakage']:+.2f}, ColdSub={sh2['causal_cold_turnover_subcomponent']:+.2f}) | "
        f"OrdA(Gap={oa['delta_target_gap']:+.2f}, Leak={oa['delta_cross_leak']:+.2f}, Cold={oa['delta_cold_turnover']:+.2f}) | "
        f"OrdB(Leak={ob['delta_future_leak_all']:+.2f}, Gap={ob['delta_target_gap_all']:+.2f})",
        flush=True,
    )
    del fold_pre_bundles, pre_LOO, pre_L1
    return out_e


# ============================================================================
# Module G (N9 & N10): Tuned Periodic beta*, Gowalla ARP, Single-Fit Timing
# ============================================================================
def run_module_G_diagnostics(ds_name, seqs, n_i, base_cfg, v11_cf_ds, v11_sec_ds):
    reg, beta, win_days = float(base_cfg["reg_weight"]), float(base_cfg["beta"]), float(base_cfg["window_days"])
    eval_unm = ds_name in UNMASKED_PRIMARY
    eval_msk = not eval_unm
    prim_key = "unmasked" if eval_unm else "masked"

    val_b, te_b, _, _, _ = build_split_bundle_v11(seqs, "GTS_90")
    pre_te, inf_te = prepare_bundle_arrays(te_b, win_days, max_seq_len=50)
    seen_te = build_seen_csr(inf_te, n_i) if eval_msk else None
    scb_te = np.power(pre_te["src_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None
    wt_te = np.power(pre_te["tgt_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None

    # 1) N9: Validation-selected periodic beta* exact test evaluation
    per_v11 = v11_sec_ds["periodic_and_shuffled_ts"][ds_name]
    best_beta_osc = float(per_v11["val_best_beta"])
    c_ml = v11_cf_ds["train_only"]["ML_Exact"]
    ti_ml = None if c_ml["tau_inf"] in (None, "inf") else float(c_ml["tau_inf"])
    X_pos_ml = {"q": build_X_pos(inf_te, n_i, ti_ml)}
    w_base = eval_kernel_v11(pre_te["src_dt"], c_ml["tau_train"], "ML_Exact", c_ml["shape"])
    W_no = solve_W_matrix(pre_te, n_i, reg, beta, w_base, scb=scb_te, w_tgt=wt_te)
    v_no = eval_queries_fast(W_no, n_i, X_pos_ml, inf_te["test_target"], seen_csr=seen_te, eval_masked=eval_msk, eval_unmasked=eval_unm)["q"][prim_key][1]
    del W_no
    if best_beta_osc == 0.0:
        v_tuned = v_no
    else:
        w_tu = (w_base * damped_osc_factor(pre_te["src_dt"], [1.0, 7.0], [best_beta_osc, best_beta_osc], 2.5, False)).astype(np.float32)
        W_tu = solve_W_matrix(pre_te, n_i, reg, beta, w_tu, scb=scb_te, w_tgt=wt_te)
        v_tuned = eval_queries_fast(W_tu, n_i, X_pos_ml, inf_te["test_target"], seen_csr=seen_te, eval_masked=eval_msk, eval_unmasked=eval_unm)["q"][prim_key][1]
        del W_tu
    st_tuned = paired_stats_v11(v_tuned, v_no)
    n9_res = {
        "val_best_beta": best_beta_osc,
        "no_osc_NDCG@10": round(float(np.mean(v_no)), 4),
        "tuned_osc_NDCG@10": round(float(np.mean(v_tuned)), 4),
        "tuned_minus_no_pp": st_tuned["abs_diff"],
        "tuned_p_ttest": st_tuned["p_ttest"],
        "fixed_beta025_NDCG@10": per_v11["means"]["Full_Osc"],
        "fixed_beta025_minus_no_pp": per_v11["full_vs_no"]["abs_diff"],
        "fixed_beta025_p_ttest": per_v11["full_vs_no"]["p_ttest"],
    }

    # 2) N10-5: Single-fit wall-clock timing (1 test fit + 1 test eval)
    c_ex = v11_cf_ds["train_only"]["Pure_Exp"]
    ti_ex = None if c_ex["tau_inf"] in (None, "inf") else float(c_ex["tau_inf"])
    t_s0 = time.time()
    w_ex = eval_kernel_v11(pre_te["src_dt"], c_ex["tau_train"], "Pure_Exp", None)
    W_ex = solve_W_matrix(pre_te, n_i, reg, beta, w_ex, scb=scb_te, w_tgt=wt_te)
    _ = eval_queries_fast(W_ex, n_i, {"q": build_X_pos(inf_te, n_i, ti_ex)}, inf_te["test_target"], seen_csr=seen_te, eval_masked=eval_msk, eval_unmasked=eval_unm)
    single_exp_s = round(time.time() - t_s0, 2)
    del W_ex

    t_s1 = time.time()
    w_ml_s = eval_kernel_v11(pre_te["src_dt"], c_ml["tau_train"], "ML_Exact", c_ml["shape"])
    W_ml_s = solve_W_matrix(pre_te, n_i, reg, beta, w_ml_s, scb=scb_te, w_tgt=wt_te)
    _ = eval_queries_fast(W_ml_s, n_i, X_pos_ml, inf_te["test_target"], seen_csr=seen_te, eval_masked=eval_msk, eval_unmasked=eval_unm)
    single_ml_s = round(time.time() - t_s1, 2)
    del W_ml_s

    timing_res = {
        "single_fit_Exp_sec": single_exp_s,
        "single_fit_ML_sec": single_ml_s,
        "full_grid_Exp_sec": v11_cf_ds["train_only"]["Pure_Exp"]["time_sec"],
        "full_grid_ML_sec": v11_cf_ds["train_only"]["ML_Exact"]["time_sec"],
    }

    # 3) N10-3: Mobility ARP@10 mechanistic breakdown (why ML+ACT-R ARP < both ML and ACT-R on Gowalla)
    arp_diag = None
    if eval_unm:
        pop_cnt = np.zeros(n_i, dtype=np.float64)
        for seq in te_b["train_seqs"]:
            for _, it in seq[:-1]:
                pop_cnt[it] += 1.0
        uniq_hist_lens = np.array([len({x[1] for x in seq[:-1][-50:]}) for seq in te_b["eval_seqs"]], dtype=np.int32)
        pct_lt10 = round(float(np.mean(uniq_hist_lens < 10) * 100.0), 2)
        mean_fallback_slots = round(float(np.mean(np.maximum(0, 10 - uniq_hist_lens))), 2)
        cb = v11_cf_ds["both"]["ML_Exact"]
        d_ac = v11_cf_ds["repeat_and_slist"]["ACT_R"]["best_d"]
        gam_h = v11_cf_ds["repeat_and_slist"]["TALE_ML_plus_ACTR"]["best_gamma"]
        top_ml, _ = get_top10_and_vec(pre_te, inf_te, n_i, reg, beta, "ML_Exact", cb["tau_train"], cb["shape"], "Both", cb["tau_q"], True)
        top_ac, _ = get_actr_top10_gts(te_b["eval_seqs"], n_i, d_ac, max_history=50)
        A_te = build_actr_log1p_sparse_custom(te_b["eval_seqs"], n_i, d_actr=d_ac, max_history=50)
        top_hy, _ = get_top10_and_vec(pre_te, inf_te, n_i, reg, beta, "ML_Exact", cb["tau_train"], cb["shape"], "Both", cb["tau_q"], True, actr_sp=A_te, w_actr=gam_h)

        # Break down ARP on users with <10 unique history items vs >=10 unique history items!
        lt10 = uniq_hist_lens < 10
        ge10 = ~lt10
        arp_ml_u = pop_cnt[top_ml].mean(axis=1)
        arp_ac_u = pop_cnt[top_ac].mean(axis=1)
        arp_hy_u = pop_cnt[top_hy].mean(axis=1)
        # Also break down repeat slots vs non-repeat (novel/fallback) slots in top-10!
        rep_pops_ml, nov_pops_ml, rep_pops_hy, nov_pops_hy, rep_pops_ac, nov_pops_ac = [], [], [], [], [], []
        for u, seq in enumerate(te_b["eval_seqs"]):
            hs = {x[1] for x in seq[:-1][-50:]}
            for it in top_ml[u]:
                (rep_pops_ml if it in hs else nov_pops_ml).append(pop_cnt[it])
            for it in top_ac[u]:
                (rep_pops_ac if it in hs else nov_pops_ac).append(pop_cnt[it])
            for it in top_hy[u]:
                (rep_pops_hy if it in hs else nov_pops_hy).append(pop_cnt[it])
        arp_diag = {
            "pct_users_lt10_unique_hist": pct_lt10,
            "mean_fallback_slots_per_user": mean_fallback_slots,
            "ARP_all": {"ML": round(float(arp_ml_u.mean()), 1), "ACT_R": round(float(arp_ac_u.mean()), 1), "ML_plus_ACTR": round(float(arp_hy_u.mean()), 1)},
            "ARP_users_lt10_uniq": {"ML": round(float(arp_ml_u[lt10].mean()), 1), "ACT_R": round(float(arp_ac_u[lt10].mean()), 1), "ML_plus_ACTR": round(float(arp_hy_u[lt10].mean()), 1)},
            "ARP_users_ge10_uniq": {"ML": round(float(arp_ml_u[ge10].mean()), 1), "ACT_R": round(float(arp_ac_u[ge10].mean()), 1), "ML_plus_ACTR": round(float(arp_hy_u[ge10].mean()), 1)},
            "mean_pop_repeat_vs_nonrepeat": {
                "ML": {"repeat_frac_pct": round(100.0 * len(rep_pops_ml) / (len(rep_pops_ml) + len(nov_pops_ml)), 1), "repeat_pop": round(float(np.mean(rep_pops_ml)), 1), "nonrepeat_pop": round(float(np.mean(nov_pops_ml)), 1)},
                "ACT_R": {"repeat_frac_pct": round(100.0 * len(rep_pops_ac) / (len(rep_pops_ac) + len(nov_pops_ac)), 1), "repeat_pop": round(float(np.mean(rep_pops_ac)), 1), "nonrepeat_pop": round(float(np.mean(nov_pops_ac)), 1)},
                "ML_plus_ACTR": {"repeat_frac_pct": round(100.0 * len(rep_pops_hy) / (len(rep_pops_hy) + len(nov_pops_hy)), 1), "repeat_pop": round(float(np.mean(rep_pops_hy)), 1), "nonrepeat_pop": round(float(np.mean(nov_pops_hy)), 1)},
            },
        }
        print(
            f"  [Mod G ARP {ds_name:14s}] <10 uniq={pct_lt10:.1f}% (slots={mean_fallback_slots:.2f}) | "
            f"ARP(<10): ML={arp_diag['ARP_users_lt10_uniq']['ML']} ACT-R={arp_diag['ARP_users_lt10_uniq']['ACT_R']} Hyb={arp_diag['ARP_users_lt10_uniq']['ML_plus_ACTR']} | "
            f"ARP(>=10): ML={arp_diag['ARP_users_ge10_uniq']['ML']} ACT-R={arp_diag['ARP_users_ge10_uniq']['ACT_R']} Hyb={arp_diag['ARP_users_ge10_uniq']['ML_plus_ACTR']}",
            flush=True,
        )

    print(
        f"  [Mod G {ds_name:14s}] N9 beta*={best_beta_osc} tuned_d={n9_res['tuned_minus_no_pp']:+.4f} vs fixed025_d={n9_res['fixed_beta025_minus_no_pp']:+.4f} | "
        f"1-fit Exp={single_exp_s:.2f}s ML={single_ml_s:.2f}s",
        flush=True,
    )
    return {"periodic_tuned_vs_fixed": n9_res, "timing_parity": timing_res, "mobility_arp_diagnostic": arp_diag}


def apply_v12_holm(out):
    """Apply Holm-Bonferroni across 7 datasets for Last & Successive targets."""
    for tname in ("First", "Last", "Successive"):
        if not all(ds in out["n1_multi_target"] for ds in DATASETS):
            continue
        for key in ("train_only_ML_vs_Exp", "both_ML_vs_Exp", "pos_only_vs_Both_ML"):
            p_map = {ds: out["n1_multi_target"][ds][tname]["stats"][key]["p_ttest"] for ds in DATASETS}
            for ds, ph in holm_correction(p_map).items():
                out["n1_multi_target"][ds][tname]["stats"][key]["p_ttest_holm7"] = float(ph)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--overwrite", action="store_true", default=False)
    args = ap.parse_args()

    t_all = time.time()
    v11_cf = json.load(open(os.path.join(P0_RES_DIR, "v11_closed_form_results.json"), encoding="utf-8"))
    v11_ls = json.load(open(os.path.join(P0_RES_DIR, "v11_lmax_and_secondary_results.json"), encoding="utf-8"))
    ra_8k = json.load(open(os.path.join(P0_RES_DIR, "route_a_tale_8kernels_results.json"), encoding="utf-8"))

    out = {
        "protocol": "V12_comprehensive_audit_and_sensitivity",
        "dataset_extended_stats": {},
        "n1_multi_target": {},
        "n4_weight_similarity": {},
        "n5_lmax_joint_selection": {},
        "n6_same_ts_tie_sensitivity": {},
        "n7_shapley_decomposition": {},
        "n8_val_selection_noise": {},
        "n9_n10_diagnostics": {},
        "total_elapsed_sec": 0.0,
    }
    if (not args.overwrite) and os.path.exists(OUT_JSON):
        try:
            out = json.load(open(OUT_JSON, encoding="utf-8"))
        except Exception:
            pass

    def _save():
        out["total_elapsed_sec"] = round(time.time() - t_all, 2)
        apply_v12_holm(out)
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)

    for ds_name in args.datasets:
        print(f"\n{'='*84}\nV12 AUDIT SUITE: {ds_name}\n{'='*84}", flush=True)
        seqs, n_u, n_i = load_dataset(ds_name)
        base_cfg = ra_8k[ds_name]["base_tale_cfg"]
        v11_cf_ds = v11_cf["splits"]["GTS_90"][ds_name]
        v11_lmax_ds = v11_ls["lmax"][ds_name]
        v11_sec_ds = v11_ls["secondary"]

        if ds_name not in out["dataset_extended_stats"]:
            lens = [len(s) for s in seqs]
            all_ts = np.concatenate([[x[0] for x in s] for s in seqs])
            span_d = (all_ts.max() - all_ts.min()) / 86400.0
            out["dataset_extended_stats"][ds_name] = {
                "n_users_total": int(n_u),
                "n_items": int(n_i),
                "n_interactions": int(sum(lens)),
                "mean_seq_len": round(float(np.mean(lens)), 1),
                "median_seq_len": round(float(np.median(lens)), 1),
                "max_seq_len": int(max(lens)),
                "time_span_days": round(float(span_d), 1),
                "time_span_years": round(float(span_d / 365.25), 2),
                "reg_weight": float(base_cfg["reg_weight"]),
                "beta_trend": float(base_cfg["beta"]),
                "window_days": float(base_cfg["window_days"]),
            }

        if ds_name not in out["n1_multi_target"] or ds_name not in out["n8_val_selection_noise"]:
            r_a, r_f = run_module_A_and_F(ds_name, seqs, n_i, base_cfg, v11_cf_ds)
            out["n1_multi_target"][ds_name] = r_a
            out["n8_val_selection_noise"][ds_name] = r_f
            _save()

        if ds_name not in out["n4_weight_similarity"]:
            out["n4_weight_similarity"][ds_name] = run_module_B_weight_sim(ds_name, seqs, n_i, base_cfg, v11_cf_ds)
            _save()

        if ds_name not in out["n5_lmax_joint_selection"]:
            out["n5_lmax_joint_selection"][ds_name] = run_module_C_lmax_val(ds_name, seqs, n_i, base_cfg, v11_lmax_ds, v11_cf_ds)
            _save()

        if ds_name in TIE_DATASETS and ds_name not in out["n6_same_ts_tie_sensitivity"]:
            out["n6_same_ts_tie_sensitivity"][ds_name] = run_module_D_ties(ds_name, seqs, n_i, base_cfg, v11_cf_ds)
            _save()

        if ds_name not in out["n7_shapley_decomposition"]:
            v11_loo_ds = v11_cf["splits"]["LOO"][ds_name]
            out["n7_shapley_decomposition"][ds_name] = run_module_E_shapley(ds_name, seqs, n_i, base_cfg, v11_cf_ds, v11_loo_ds)
            _save()

        if ds_name not in out["n9_n10_diagnostics"]:
            out["n9_n10_diagnostics"][ds_name] = run_module_G_diagnostics(ds_name, seqs, n_i, base_cfg, v11_cf_ds, v11_sec_ds)
            _save()

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nALL V12 AUDIT & SENSITIVITY EXPERIMENTS COMPLETE in {time.time()-t_all:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
