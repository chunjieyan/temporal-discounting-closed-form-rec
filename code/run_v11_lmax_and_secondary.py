"""
V11 L_max Truncation Sensitivity (M3) & Complete GTS_90 Secondary Suite (M5a-d, M8)
====================================================================================
Executes strictly under GTS_90 (<= P80 -> (P80, P90] temporal val, <= P90 -> > P90 test)
with zero V1/LOO holdover metrics:

  Part 1 (--parts lmax): M3 Truncation Window Sensitivity L_max in {20, 50, 200, Full}
    - Evaluates Constant, Pure_Exp, TALE_Clipped, Log_Decay, ML_Exact (Train-Only & Both),
      Positional-Only, and Personal-Freq (mobility) across all 7 datasets using memory-safe
      chunked Gram accumulation + unified paired_stats_v11.

  Part 2 (--parts secondary): M5a-d & M8 GTS_90 Re-Verification
    - M5a: Beyond-Accuracy Top-10 audit (Cov@10, LT@10, ARP@10, Nov@10, Gini@10) + F4 Holm
    - M5b: User-level heterogeneity (quartiles + Spearman), Foursquare-TKY 121-category
           mapping on 1,916 GTS_90 test targets, and stratified subgroup breakdown
    - M5c: Periodic modulation ablation (No_Osc, Full_Osc, Envelope_Only, Single_1d,
           Single_7d, Random_Per, amplitude sweep) + 3-regime Shuffled_TS on GTS_90
    - M5d: Retuned Dual-Branch closed-form baseline on GTS_90 (5 standard datasets)
    - M8 : Dataset structural feature summary (% dropped by L50, burstiness p90/p50, etc.)

Outputs incrementally to p0_experiments/results/v11_lmax_and_secondary_results.json.
"""

import argparse
from collections import Counter
import gc
import json
import math
import os
import time
import numpy as np
import scipy.sparse as sp
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

from core import (
    ALL_DATASET_PATHS,
    FINE_TS_DATASETS,
    P0_RES_DIR,
    build_cf_features,
    damped_osc_factor,
    eval_cf_batched,
    holm_correction,
    invert_gram_fast,
    load_dataset,
    _csr_to_torch_gpu,
)
from run_e1_closed_form import compute_causal_trend_counts
from run_e2_e3_e4 import get_base_params
from run_v3_part1_experiments import (
    assign_quartiles,
    bootstrap_spearman,
    compute_user_temporal_stats,
    load_fsq_item_categories,
    map_fsq_macro_category,
)
from run_v3_part2_widened_grid_and_osc import shuffle_user_gaps
from run_v3_part3_beyond_accuracy import compute_beyond_accuracy
from run_v4_part2_controls_and_robustness import build_actr_log1p_sparse_custom
from v4_helpers import cpu_sym_spd_inverse
from run_v11_closed_form_main import (
    DATASETS,
    POS_INF_CURVE_HORIZONS,
    POS_INF_CURVE_LABELS,
    POS_INF_TUNE_HORIZONS,
    POS_INF_TUNE_LABELS,
    POS_TR_HORIZONS,
    POS_TR_LABELS,
    TAU_GRID_6,
    UNMASKED_PRIMARY,
    block2x2_gpu_spd_inverse,
    block_cublas_W,
    build_X_pos,
    build_X_rt,
    build_seen_csr,
    build_split_bundle_v11,
    eval_from_W,
    eval_kernel_v11,
    eval_personal_and_actr_fast,
    paired_stats_v11,
    prepare_bundle_arrays,
    solve_W_matrix,
    tau_lbl,
)

V11_CF_JSON = os.path.join(P0_RES_DIR, "v11_closed_form_results.json")
OUT_JSON = os.path.join(P0_RES_DIR, "v11_lmax_and_secondary_results.json")

from scipy.special import rgamma

LMAX_KERNELS = [
    ("Constant", [None]),
    ("Pure_Exp", [None]),
    ("TALE_Clipped", [0.02, 0.10, 0.40]),
    ("ML_Exact", [0.30, 0.55, 0.80]),
]


# ============================================================================
# Helper: GPU Kernel Evaluator + Zero-Disk Chunked Gram Accumulator
# ============================================================================
_GPU_ML_TABLES = {}


def _get_gpu_ml_table(alpha):
    key = round(float(alpha), 4)
    if key not in _GPU_ML_TABLES:
        lx_min, lx_max, n_pts = -14.0, 18.5, 2048
        xg = np.exp(np.linspace(lx_min, lx_max, n_pts))
        yg = np.log(np.maximum(eval_kernel_v11(xg, 1.0, "ML_Exact", key), 1e-300)).astype(np.float32)
        tab_g = torch.from_numpy(yg).to("cuda")
        # Quick startup accuracy check against exact CPU evaluator
        if len(_GPU_ML_TABLES) == 0:
            xt = np.geomspace(1e-5, 1e6, 50)
            ref = eval_kernel_v11(xt, 1.0, "ML_Exact", key)
            xt_g = torch.from_numpy(xt.astype(np.float32)).to("cuda")
            u = (torch.log(xt_g) - lx_min) * ((n_pts - 1) / (lx_max - lx_min))
            idx = u.long().clamp(0, n_pts - 2)
            frac = u - idx.float()
            approx = torch.exp(tab_g[idx] + frac * (tab_g[idx + 1] - tab_g[idx])).cpu().numpy()
            max_rel = float(np.max(np.abs(approx - ref) / np.maximum(ref, 1e-12)))
            assert max_rel < 1e-4, f"GPU ML spline relative error too large: {max_rel}"
        _GPU_ML_TABLES[key] = (tab_g, lx_min, lx_max, n_pts, float(rgamma(1.0 + key)), float(rgamma(1.0 - key)))
    return _GPU_ML_TABLES[key]


def eval_kernel_gpu(dt_g, tau, kn, shp):
    if kn == "Constant" or tau is None or (isinstance(tau, float) and math.isinf(tau)):
        return torch.ones_like(dt_g, dtype=torch.float32)
    x = dt_g / float(tau)
    if kn == "Pure_Exp":
        return torch.exp(-x)
    if kn == "TALE_Clipped":
        return torch.clamp(torch.exp(-x), min=float(shp))
    if kn == "ML_Exact":
        a = float(shp)
        tab_g, lx_min, lx_max, n_pts, c_small, c_large = _get_gpu_ml_table(a)
        inv_step = (n_pts - 1) / (lx_max - lx_min)
        x_min, x_max = math.exp(lx_min), math.exp(lx_max)
        out = torch.ones_like(x, dtype=torch.float32)
        m_small = (x > 0.0) & (x < x_min)
        if m_small.any():
            xs = x[m_small]
            out[m_small] = 1.0 - torch.pow(xs, a) * c_small
        m_mid = (x >= x_min) & (x <= x_max)
        if m_mid.any():
            xm = x[m_mid]
            u = (torch.log(xm) - lx_min) * inv_step
            idx = u.long().clamp(0, n_pts - 2)
            frac = u - idx.float()
            out[m_mid] = torch.exp(tab_g[idx] + frac * (tab_g[idx + 1] - tab_g[idx]))
        m_large = x > x_max
        if m_large.any():
            xl = x[m_large]
            out[m_large] = torch.pow(xl, -a) * c_large
        return out
    raise ValueError(f"Unsupported GPU kernel: {kn}")


def prepare_inf_only(eval_seqs, max_seq_len=50):
    n_u = len(eval_seqs)
    inf_u, inf_i, inf_pos, inf_dt = [], [], [], []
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
        if max_seq_len is not None and len(tr) > max_seq_len:
            tr = tr[-max_seq_len:]
        m = len(tr)
        ts_tr = np.array([x[0] for x in tr], dtype=np.float64) / 86400.0
        inf_u.append(np.full(m, u, dtype=np.int32))
        inf_i.append(np.array([x[1] for x in tr], dtype=np.int32))
        inf_pos.append(np.arange(m - 1, -1, -1, dtype=np.float64))
        inf_dt.append(np.maximum(0.0, ts_tr[-1] - ts_tr))
    return {
        "n_users": n_u,
        "inf_u": np.concatenate(inf_u),
        "inf_i": np.concatenate(inf_i),
        "inf_pos": np.concatenate(inf_pos),
        "inf_dt": np.concatenate(inf_dt),
        "test_target": test_target,
        "seen_sets": seen_sets,
        "seen_rows": np.asarray(seen_r, dtype=np.int32),
        "seen_cols": np.asarray(seen_c, dtype=np.int32),
    }


def prebuild_edge_chunks(train_seqs, tc, max_seq_len, beta, max_chunk_rows=2000, max_chunk_edges=6_000_000):
    """
    Runs sequence-to-pair extraction ONCE per (bundle, L_max) in RAM with compact float32/int16
    arrays (no disk compression overhead).
    """
    chunks = []
    sr, sc, sdt, spos, scnt, tr, tc_arr, tcnt = [], [], [], [], [], [], [], []
    row_cnt = 0
    edge_cnt = 0
    total_edges = 0
    use_beta = abs(beta) > 1e-12

    def _emit():
        nonlocal sr, sc, sdt, spos, scnt, tr, tc_arr, tcnt, row_cnt, edge_cnt, total_edges
        if row_cnt == 0:
            return
        rows_b = np.concatenate(sr).astype(np.int32)
        sc_arr = np.concatenate(sc).astype(np.int32)
        tc_row = np.asarray(tc_arr, dtype=np.int32)
        scb_b = np.power(np.concatenate(scnt), beta).astype(np.float32) if use_beta else None
        tcnt_row = np.power(np.asarray(tcnt, dtype=np.float64), beta).astype(np.float32) if use_beta else np.ones(row_cnt, dtype=np.float32)
        d = {
            "rows": rows_b,
            "cols": sc_arr,
            "dt": np.concatenate(sdt).astype(np.float32),
            "pos": np.concatenate(spos).astype(np.float32),
            "scb": scb_b,
            "tr": np.asarray(tr, dtype=np.int32),
            "tc": tc_row,
            "tc_edge": tc_row[rows_b],
            "tcnt_edge": tcnt_row[rows_b],
            "tcnt": tcnt_row,
            "row_cnt": int(row_cnt),
        }
        total_edges += int(rows_b.shape[0])
        chunks.append(d)
        sr, sc, sdt, spos, scnt, tr, tc_arr, tcnt = [], [], [], [], [], [], [], []
        row_cnt = 0
        edge_cnt = 0

    for u, seq in enumerate(train_seqs):
        tr_seq = seq[:-1]
        cnts = tc[u]
        if max_seq_len is not None and len(tr_seq) > max_seq_len:
            tr_seq = tr_seq[-max_seq_len:]
            cnts = cnts[-max_seq_len:]
        m = len(tr_seq)
        if m < 2:
            continue
        ts = np.array([x[0] for x in tr_seq], dtype=np.float64) / 86400.0
        its = np.array([x[1] for x in tr_seq], dtype=np.int32)
        for j in range(m - 1):
            n_src = j + 1
            sr.append(np.full(n_src, row_cnt, dtype=np.int32))
            sc.append(its[:n_src])
            sdt.append(np.maximum(0.0, ts[j + 1] - ts[:n_src]))
            spos.append(np.arange(n_src, 0, -1, dtype=np.float32))
            if use_beta:
                scnt.append(cnts[:n_src])
                tcnt.append(cnts[j + 1])
            tr.append(row_cnt)
            tc_arr.append(its[j + 1])
            row_cnt += 1
            edge_cnt += n_src
            if (max_chunk_rows is not None and row_cnt >= max_chunk_rows) or edge_cnt >= max_chunk_edges:
                _emit()
    _emit()
    return {"chunks": chunks, "total_edges": total_edges}


def solve_W_from_chunks(chunk_pack, num_items, reg_weight, beta, kn, tau, shp, is_pos=False, sd_buf=None):
    use_cuda = torch.cuda.is_available()
    use_gpu_scatter = (use_cuda and num_items <= 8500)

    if use_gpu_scatter:
        G_g = torch.zeros((num_items, num_items), device="cuda", dtype=torch.float32)
        K_g = torch.zeros((num_items, num_items), device="cuda", dtype=torch.float32)
        K_flat = K_g.view(-1)
        for ch in chunk_pack["chunks"]:
            rc = ch["row_cnt"]
            rows_g = torch.from_numpy(ch["rows"]).to("cuda", dtype=torch.long, non_blocking=True)
            cols_g = torch.from_numpy(ch["cols"]).to("cuda", dtype=torch.long, non_blocking=True)
            tc_e_g = torch.from_numpy(ch["tc_edge"]).to("cuda", dtype=torch.long, non_blocking=True)
            tcnt_e_g = torch.from_numpy(ch["tcnt_edge"]).to("cuda", dtype=torch.float32, non_blocking=True)

            if is_pos:
                pos_g = torch.from_numpy(ch["pos"]).to("cuda", dtype=torch.float32, non_blocking=True)
                w_raw_g = torch.ones_like(pos_g) if tau is None else torch.exp(-pos_g / float(tau))
                del pos_g
            else:
                dt_g = torch.from_numpy(ch["dt"]).to("cuda", dtype=torch.float32, non_blocking=True)
                w_raw_g = eval_kernel_gpu(dt_g, tau, kn, shp)
                del dt_g

            if ch["scb"] is not None:
                scb_g = torch.from_numpy(ch["scb"]).to("cuda", dtype=torch.float32, non_blocking=True)
                w_src_g = w_raw_g * scb_g
                del scb_g, w_raw_g
            else:
                w_src_g = w_raw_g

            sd_buf[:rc].zero_()
            sd_buf[:rc].index_put_((rows_g, cols_g), w_src_g, accumulate=True)
            G_g.addmm_(sd_buf[:rc].T, sd_buf[:rc])
            K_flat.index_add_(0, cols_g * num_items + tc_e_g, w_src_g * tcnt_e_g)
            del rows_g, cols_g, tc_e_g, tcnt_e_g, w_src_g

        G_g.diagonal().add_(float(reg_weight))
        torch.linalg.cholesky(G_g, out=G_g)
        W_g = torch.cholesky_solve(K_g, G_g, upper=False)
        del G_g, K_g
        out_h = {"W_g": W_g.cpu()}
        torch.cuda.empty_cache()
        return out_h

    # Path 2: n_i > 8500 -> Fast In-RAM Chunked SciPy CSR + 2x2 Block Schur
    G = np.zeros((num_items, num_items), dtype=np.float32)
    K = sp.csr_matrix((num_items, num_items), dtype=np.float32)
    for ch in chunk_pack["chunks"]:
        rc = ch["row_cnt"]
        if is_pos:
            w_raw = np.ones_like(ch["pos"], dtype=np.float32) if tau is None else np.exp(-ch["pos"] / float(tau)).astype(np.float32)
        else:
            w_raw = eval_kernel_v11(ch["dt"], tau, kn, shp)
        w_src = (w_raw * ch["scb"]).astype(np.float32, copy=False) if ch["scb"] is not None else w_raw
        S_b = sp.csr_matrix((w_src, (ch["rows"], ch["cols"])), shape=(rc, num_items), dtype=np.float32)
        T_b = sp.csr_matrix((ch["tcnt"], (ch["tr"], ch["tc"])), shape=(rc, num_items), dtype=np.float32)
        K = (K + (S_b.T @ T_b)).tocsr()
        G_blk = (S_b.T @ S_b).toarray()
        np.add(G, G_blk, out=G)
        del S_b, T_b, G_blk, w_src

    G = 0.5 * (G + G.T)
    G[np.arange(num_items), np.arange(num_items)] += np.float32(reg_weight)
    try:
        P_np = block2x2_gpu_spd_inverse(G)
    except Exception as e:
        print(f"    [Schur fallback -> CPU LAPACK] {e}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        P_np = cpu_sym_spd_inverse(G)
    del G
    W_np = block_cublas_W(P_np, K, order="F")
    del P_np, K
    return {"W_np": W_np}


# ============================================================================
# Part 1: M3 L_max in {20, 50, 200, Full}
# ============================================================================
def run_lmax_for_dataset(ds_name, base_cfg, v11_cf_ds=None):
    seqs, n_u, n_i = load_dataset(ds_name)
    val_b, te_b, meta, _, _ = build_split_bundle_v11(seqs, "GTS_90")
    reg = float(base_cfg["reg_weight"])
    beta = float(base_cfg["beta"])
    win_days = float(base_cfg["window_days"])
    tau_grid = TAU_GRID_6[ds_name]
    eval_unm = ds_name in UNMASKED_PRIMARY
    eval_msk = not eval_unm
    prim_key = "unmasked" if eval_unm else "masked"

    tc_val = compute_causal_trend_counts(val_b["train_seqs"], window_days=win_days)
    tc_te = compute_causal_trend_counts(te_b["train_seqs"], window_days=win_days)

    max_obs_len = max(len(s) - 1 for s in te_b["train_seqs"])
    pct_dropped_L50 = round(100.0 * sum(max(0, len(s) - 1 - 50) for s in te_b["train_seqs"]) / max(sum(len(s) - 1 for s in te_b["train_seqs"]), 1), 2)

    ds_lmax = {
        "max_observed_prefix": int(max_obs_len),
        "pct_interactions_dropped_by_L50": pct_dropped_L50,
        "by_Lmax": {},
    }

    use_gpu_scatter = (torch.cuda.is_available() and n_i <= 8500)
    max_cr = (2000 if n_i <= 4500 else 1000) if use_gpu_scatter else None
    sd_buf = torch.zeros((max_cr, n_i), device="cuda", dtype=torch.float32) if use_gpu_scatter else None

    for L_val in (20, 50, 200, None):
        L_key = "Full" if L_val is None else str(L_val)
        if L_val == 50 and v11_cf_ds is not None:
            ds_lmax["by_Lmax"]["50"] = {
                "elapsed_sec": 0.0,
                "reused_from_v11_closed_form": True,
                "train_only": {k: v11_cf_ds["train_only"][k] for k, _ in LMAX_KERNELS},
                "both": {k: v11_cf_ds["both"][k] for k, _ in LMAX_KERNELS},
                "positional_only": v11_cf_ds["positional_only"],
                "personal_freq": v11_cf_ds["repeat_and_slist"]["Personal_Freq"] if eval_unm else None,
                "stats": {
                    "train_only_ML_vs_Exp": v11_cf_ds["stats"]["train_only"]["ML_Exact_vs_Pure_Exp"],
                    "both_ML_vs_Exp": v11_cf_ds["stats"]["both"]["ML_Exact_vs_Pure_Exp"],
                    "train_only_ML_vs_Const": v11_cf_ds["stats"]["train_only"]["ML_Exact_vs_Constant"],
                    "pos_only_vs_Both_ML": v11_cf_ds["stats"]["horizon_and_repeat"]["PositionalOnly_vs_Both_ML_Exact"],
                },
            }
            print(f"  [L_max {ds_name:14s} | L=50  ] reused directly from v11_closed_form_results.json", flush=True)
            continue

        if L_val in (200, None) and max_obs_len <= 50 and "50" in ds_lmax["by_Lmax"]:
            ds_lmax["by_Lmax"][L_key] = ds_lmax["by_Lmax"]["50"]
            print(f"  [L_max {ds_name:14s}] L={L_key:4s} identical to L=50 (max_obs={max_obs_len})", flush=True)
            continue

        t_l0 = time.time()
        inf_val = prepare_inf_only(val_b["eval_seqs"], max_seq_len=L_val)
        seen_val = build_seen_csr(inf_val, n_i) if eval_msk else None
        X_pos_val = {f"pos|{l}": build_X_pos(inf_val, n_i, ti) for l, ti in zip(POS_INF_CURVE_LABELS, POS_INF_CURVE_HORIZONS)}
        use_batch_cache = (n_i > 8500 and torch.cuda.is_available())

        # Stage 1: Build val chunks ONCE, select all winning configs, then free chunks_val!
        chunks_val = prebuild_edge_chunks(val_b["train_seqs"], tc_val, L_val, beta, max_chunk_rows=max_cr, max_chunk_edges=3_500_000 if use_gpu_scatter else 8_000_000)
        W_const_val = None
        selected_cfgs = {}

        for kn, shape_list in LMAX_KERNELS:
            best_tr_v, best_tr_cfg = -1.0, None
            best_bo_v, best_bo_cfg = -1.0, None
            taus_to_eval = [None] if kn == "Constant" else tau_grid

            for shp in shape_list:
                if kn == "Constant":
                    X_rt_val = {"rt|inf": build_X_rt(inf_val, n_i, "Constant", None, None)}
                else:
                    X_rt_val = {f"rt|{tau_lbl(tq)}": build_X_rt(inf_val, n_i, kn, tq, shp) for tq in tau_grid}
                X_all_val = {**X_pos_val, **X_rt_val}
                keys_val = list(X_all_val.keys())
                X_stack_val = sp.vstack([X_all_val[k] for k in keys_val], format="csr")
                X_batches_gpu = (
                    [_csr_to_torch_gpu(X_stack_val[r0:min(X_stack_val.shape[0], r0 + 25000)]) for r0 in range(0, X_stack_val.shape[0], 25000)]
                    if use_batch_cache else None
                )

                for t_tr in taus_to_eval:
                    is_flat = (kn == "Constant" or t_tr is None)
                    if is_flat and W_const_val is not None:
                        W_h = W_const_val
                    else:
                        W_h = solve_W_from_chunks(chunks_val, n_i, reg, beta, kn, t_tr, shp, is_pos=False, sd_buf=sd_buf)
                        if is_flat:
                            W_const_val = W_h
                    vr = eval_from_W(
                        W_h, n_i, X_all_val, inf_val["test_target"],
                        seen_csr=seen_val, eval_masked=eval_msk, eval_unmasked=eval_unm,
                        X_stack_pre=X_stack_val, keys_pre=keys_val, X_batches_gpu=X_batches_gpu,
                    )
                    if not is_flat:
                        del W_h
                    for pl in POS_INF_CURVE_LABELS:
                        v_sc = vr[f"pos|{pl}"][prim_key][0]["NDCG@10"]
                        if v_sc > best_tr_v:
                            best_tr_v, best_tr_cfg = v_sc, (t_tr, shp, pl)
                    for qk in X_rt_val.keys():
                        tq_str = qk.split("|")[1]
                        tq_val = None if tq_str == "inf" else float(tq_str)
                        v_sc = vr[qk][prim_key][0]["NDCG@10"]
                        if v_sc > best_bo_v:
                            best_bo_v, best_bo_cfg = v_sc, (t_tr, shp, tq_val, qk)
                del X_rt_val, X_all_val, X_stack_val, X_batches_gpu
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            selected_cfgs[kn] = (best_tr_cfg, best_bo_cfg)

        del W_const_val
        X_pos_tune_val = {f"pos|{l}": X_pos_val[f"pos|{l}"] for l in POS_INF_TUNE_LABELS}
        best_po_v, best_po_cfg = -1.0, None
        for p_tr_lbl, p_tr_val in zip(POS_TR_LABELS, POS_TR_HORIZONS):
            W_hp = solve_W_from_chunks(chunks_val, n_i, reg, beta, "Constant", p_tr_val, None, is_pos=True, sd_buf=sd_buf)
            vr_p = eval_from_W(W_hp, n_i, X_pos_tune_val, inf_val["test_target"], seen_csr=seen_val, eval_masked=eval_msk, eval_unmasked=eval_unm)
            del W_hp
            for pl in POS_INF_TUNE_LABELS:
                v_sc = vr_p[f"pos|{pl}"][prim_key][0]["NDCG@10"]
                if v_sc > best_po_v:
                    best_po_v, best_po_cfg = v_sc, (p_tr_lbl, pl)

        del chunks_val, inf_val, seen_val, X_pos_val, X_pos_tune_val
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Stage 2: Build test chunks ONCE, run winning configs, then free!
        inf_te = prepare_inf_only(te_b["eval_seqs"], max_seq_len=L_val)
        seen_te = build_seen_csr(inf_te, n_i) if eval_msk else None
        X_pos_te = {f"pos|{l}": build_X_pos(inf_te, n_i, ti) for l, ti in zip(POS_INF_CURVE_LABELS, POS_INF_CURVE_HORIZONS)}
        chunks_te = prebuild_edge_chunks(te_b["train_seqs"], tc_te, L_val, beta, max_chunk_rows=max_cr, max_chunk_edges=3_500_000 if use_gpu_scatter else 8_000_000)

        W_const_te = None
        tr_res, bo_res, vecs_tr, vecs_bo = {}, {}, {}, {}
        for kn, _ in LMAX_KERNELS:
            best_tr_cfg, best_bo_cfg = selected_cfgs[kn]
            te_jobs = {}
            te_jobs.setdefault((best_tr_cfg[0], best_tr_cfg[1]), []).append(("tr", f"pos|{best_tr_cfg[2]}", X_pos_te[f"pos|{best_tr_cfg[2]}"]))
            te_jobs.setdefault((best_bo_cfg[0], best_bo_cfg[1]), []).append(("bo", best_bo_cfg[3], build_X_rt(inf_te, n_i, kn, best_bo_cfg[2], best_bo_cfg[1])))
            role_out = {}
            for (t_tr, shp), items in te_jobs.items():
                is_flat = (kn == "Constant" or t_tr is None)
                if is_flat and W_const_te is not None:
                    W_ht = W_const_te
                else:
                    W_ht = solve_W_from_chunks(chunks_te, n_i, reg, beta, kn, t_tr, shp, is_pos=False, sd_buf=sd_buf)
                    if is_flat:
                        W_const_te = W_ht
                X_sub = {f"{role}::{qk}": xsp for role, qk, xsp in items}
                tr_r = eval_from_W(W_ht, n_i, X_sub, inf_te["test_target"], seen_csr=seen_te, eval_masked=eval_msk, eval_unmasked=eval_unm)
                if not is_flat:
                    del W_ht
                for role, qk, _ in items:
                    role_out[role] = tr_r[f"{role}::{qk}"][prim_key]

            tr_s, tr_v, _ = role_out["tr"]
            bo_s, bo_v, _ = role_out["bo"]
            vecs_tr[kn] = tr_v
            vecs_bo[kn] = bo_v
            tr_res[kn] = {"tau_train": best_tr_cfg[0], "shape": best_tr_cfg[1], "tau_inf": best_tr_cfg[2], **tr_s}
            bo_res[kn] = {"tau_train": best_bo_cfg[0], "shape": best_bo_cfg[1], "tau_q": best_bo_cfg[2], **bo_s}

        p_val_te = None if best_po_cfg[0] == "inf" else float(best_po_cfg[0])
        W_hp_te = solve_W_from_chunks(chunks_te, n_i, reg, beta, "Constant", p_val_te, None, is_pos=True, sd_buf=sd_buf)
        tr_po = eval_from_W(W_hp_te, n_i, {f"pos|{best_po_cfg[1]}": X_pos_te[f"pos|{best_po_cfg[1]}"]}, inf_te["test_target"], seen_csr=seen_te, eval_masked=eval_msk, eval_unmasked=eval_unm)
        del W_hp_te, W_const_te, chunks_te, inf_te, seen_te, X_pos_te
        po_s, po_v, _ = tr_po[f"pos|{best_po_cfg[1]}"][prim_key]
        pos_res = {"tau_pos_tr": best_po_cfg[0], "tau_pos_inf": best_po_cfg[1], **po_s}

        pf_res = None
        if eval_unm:
            pf_sum, _, _, _ = eval_personal_and_actr_fast(te_b["eval_seqs"], n_i, [0.05], max_history=L_val)
            pf_res = pf_sum

        st_lmax = {
            "train_only_ML_vs_Exp": paired_stats_v11(vecs_tr["ML_Exact"], vecs_tr["Pure_Exp"]),
            "both_ML_vs_Exp": paired_stats_v11(vecs_bo["ML_Exact"], vecs_bo["Pure_Exp"]),
            "train_only_ML_vs_Const": paired_stats_v11(vecs_tr["ML_Exact"], vecs_tr["Constant"]),
            "pos_only_vs_Both_ML": paired_stats_v11(po_v, vecs_bo["ML_Exact"]),
        }
        elapsed = round(time.time() - t_l0, 1)
        ds_lmax["by_Lmax"][L_key] = {
            "elapsed_sec": elapsed,
            "train_only": tr_res,
            "both": bo_res,
            "positional_only": pos_res,
            "personal_freq": pf_res,
            "stats": st_lmax,
        }
        print(
            f"  [L_max {ds_name:14s} | L={L_key:4s}] Const={tr_res['Constant']['NDCG@10']:5.2f} "
            f"Exp(Tr)={tr_res['Pure_Exp']['NDCG@10']:5.2f} ML(Tr)={tr_res['ML_Exact']['NDCG@10']:5.2f} "
            f"(d={st_lmax['train_only_ML_vs_Exp']['abs_diff']:+.2f}) | "
            f"Both Exp={bo_res['Pure_Exp']['NDCG@10']:5.2f} ML={bo_res['ML_Exact']['NDCG@10']:5.2f} "
            f"(d={st_lmax['both_ML_vs_Exp']['abs_diff']:+.2f}) | Pos={pos_res['NDCG@10']:5.2f} | {elapsed:.1f}s",
            flush=True,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    del sd_buf
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ds_lmax


# ============================================================================
# Part 2: M5a-d & M8 Strictly under GTS_90
# ============================================================================
def get_top10_and_vec(pre_te, inf_te, n_i, reg, beta, kn, tau_tr, shp, inf_mode, tau_inf, eval_unm, seen_csr=None, actr_sp=None, w_actr=0.0):
    w_src = eval_kernel_v11(pre_te["src_dt"], tau_tr, kn, shp)
    W_h = solve_W_matrix(pre_te, n_i, reg, beta, w_src)
    if inf_mode == "Train-Only":
        w_q = np.ones_like(inf_te["inf_pos"], dtype=np.float32) if tau_inf in (None, "inf") else np.exp(-inf_te["inf_pos"] / float(tau_inf)).astype(np.float32)
    else:
        w_q = eval_kernel_v11(inf_te["inf_dt"], tau_inf, kn, shp)
    X_q = sp.csr_matrix((w_q, (inf_te["inf_u"], inf_te["inf_i"])), shape=(inf_te["n_users"], n_i), dtype=np.float32)

    n_u = inf_te["n_users"]
    tgt_sub = inf_te["test_target"][:, None]
    top10_all = np.zeros((n_u, 10), dtype=np.int32)
    n10_u = np.zeros(n_u, dtype=np.float64)
    use_cuda = torch.cuda.is_available()
    dev = "cuda" if use_cuda else "cpu"
    W_g = W_h["W_g"].to(dev) if (use_cuda and "W_g" in W_h) else None
    W_np = W_h.get("W_np")

    b_u = 1500
    for u0 in range(0, n_u, b_u):
        u1 = min(n_u, u0 + b_u)
        if W_g is not None:
            Xb_g = _csr_to_torch_gpu(X_q[u0:u1])
            sub_g = torch.sparse.mm(Xb_g, W_g)
            del Xb_g
        else:
            sub_np = (X_q[u0:u1] @ W_np).astype(np.float32, copy=False)
            sub_g = torch.from_numpy(sub_np).to(dev)
            del sub_np
        if actr_sp is not None and w_actr > 0.0:
            s_a = torch.from_numpy(actr_sp[u0:u1].toarray().astype(np.float32, copy=False)).to(dev)
            zt = (sub_g - sub_g.mean(dim=1, keepdim=True)) / sub_g.std(dim=1, unbiased=False, keepdim=True).clamp(min=1e-6)
            za = (s_a - s_a.mean(dim=1, keepdim=True)) / s_a.std(dim=1, unbiased=False, keepdim=True).clamp(min=1e-6)
            sub_g = zt + float(w_actr) * za
            del s_a, zt, za
        if not eval_unm and seen_csr is not None:
            sc = seen_csr[u0:u1].tocoo()
            if sc.nnz > 0:
                sub_g[torch.from_numpy(sc.row.astype(np.int64)).to(dev), torch.from_numpy(sc.col.astype(np.int64)).to(dev)] = -1e30
        _, tk = torch.topk(sub_g, 10, dim=1)
        st = tk.cpu().numpy().astype(np.int32)
        del sub_g, tk
        top10_all[u0:u1] = st
        h10 = st == tgt_sub[u0:u1]
        r10 = np.where(h10)
        n10_u[u0 + r10[0]] = (1.0 / np.log2(r10[1] + 2.0)) * 100.0
    del W_h, W_g, W_np
    if use_cuda:
        torch.cuda.empty_cache()
    return top10_all, n10_u


def get_actr_top10_gts(eval_seqs, n_i, d_actr, max_history=50):
    n_u = len(eval_seqs)
    pop_cnt = np.zeros(n_i, dtype=np.float64)
    for seq in eval_seqs:
        for _, it in seq[:-1]:
            pop_cnt[it] += 1.0
    pop_top15 = np.argsort(-pop_cnt)[:15].tolist()
    delta_days = 1e-4
    top10_all = np.zeros((n_u, 10), dtype=np.int32)
    n10_u = np.zeros(n_u, dtype=np.float64)
    for u, seq in enumerate(eval_seqs):
        tgt = seq[-1][1]
        tr = seq[:-1][-max_history:]
        t_last = tr[-1][0] / 86400.0
        act = {}
        for ts, it in tr:
            dt = max(0.0, t_last - ts / 86400.0) + delta_days
            act[it] = act.get(it, 0.0) + (dt ** (-d_actr))
        ranked = sorted(act.keys(), key=lambda it: (act[it], pop_cnt[it]), reverse=True)[:10]
        if len(ranked) < 10:
            s_r = set(ranked)
            for p_it in pop_top15:
                if p_it not in s_r:
                    ranked.append(p_it)
                    s_r.add(p_it)
                    if len(ranked) >= 10:
                        break
        top10_all[u] = ranked[:10]
        if tgt in ranked[:10]:
            rk = ranked[:10].index(tgt)
            n10_u[u] = (1.0 / math.log2(rk + 2.0)) * 100.0
    return top10_all, n10_u


def run_secondary_gts90(v11_cf, ra_8k, sec_out=None, save_cb=None):
    if not sec_out:
        sec_out = {
            "protocol": "GTS_90_L50",
            "beyond_accuracy": {},
            "user_heterogeneity": {},
            "fsq_venue_categories": {},
            "stratified_subgroups": {},
            "periodic_and_shuffled_ts": {},
            "dual_branch": {},
            "dataset_profiles": {},
            "_done_datasets": [],
        }
    sec_out.setdefault("_done_datasets", [])
    idx2rawcat = load_fsq_item_categories()

    for ds_name in DATASETS:
        if ds_name in sec_out["_done_datasets"]:
            print(f"  [Skip Secondary] {ds_name} already completed", flush=True)
            continue
        t_d0 = time.time()
        print(f"\n{'='*78}\nV11 GTS_90 SECONDARY SUITE: {ds_name}\n{'='*78}", flush=True)
        seqs, n_u, n_i = load_dataset(ds_name)
        base_cfg = ra_8k[ds_name]["base_tale_cfg"]
        reg, beta, win_days = float(base_cfg["reg_weight"]), float(base_cfg["beta"]), float(base_cfg["window_days"])
        eval_unm = ds_name in UNMASKED_PRIMARY
        eval_msk = not eval_unm
        prim_key = "unmasked" if eval_unm else "masked"

        cf_ds = v11_cf["splits"]["GTS_90"][ds_name]
        val_b, te_b, meta, warm_mask, _ = build_split_bundle_v11(seqs, "GTS_90")
        pre_val, inf_val = prepare_bundle_arrays(val_b, win_days, max_seq_len=50)
        pre_te, inf_te = prepare_bundle_arrays(te_b, win_days, max_seq_len=50)
        seen_val = build_seen_csr(inf_val, n_i) if eval_msk else None
        seen_te = build_seen_csr(inf_te, n_i) if eval_msk else None

        # Pre-cutoff item popularity for Beyond-Accuracy & Stratified Popularity Tiers
        pop_cnt = np.zeros(n_i, dtype=np.float64)
        n_tr_tot = 0
        for seq in te_b["train_seqs"]:
            for _, it in seq[:-1]:
                pop_cnt[it] += 1.0
                n_tr_tot += 1

        # ------------------------------------------------------------------
        # M5a: Beyond-Accuracy Top-10 under GTS_90
        # ------------------------------------------------------------------
        ba_ds = {"mode": "Unmasked" if eval_unm else "Masked", "models": {}, "stats_ML_vs_Exp": {}}
        uv_ba = {}
        for kname in ("Pure_Exp", "TALE_Clipped", "Log_Decay", "ML_Exact"):
            c = cf_ds["train_only"][kname]
            top10, n10_chk = get_top10_and_vec(
                pre_te, inf_te, n_i, reg, beta, kname, c["tau_train"], c["shape"], "Train-Only", c["tau_inf"], eval_unm, seen_csr=seen_te
            )
            ba, uvs = compute_beyond_accuracy(top10, pop_cnt, n_tr_tot, n_i)
            ba["NDCG@10_check"] = round(float(np.mean(n10_chk)), 4)
            ba_ds["models"][kname] = ba
            uv_ba[kname] = uvs
        if eval_unm:
            cb = cf_ds["both"]["ML_Exact"]
            top10_b, n10_b = get_top10_and_vec(
                pre_te, inf_te, n_i, reg, beta, "ML_Exact", cb["tau_train"], cb["shape"], "Both", cb["tau_q"], True
            )
            ba_b, uvs_b = compute_beyond_accuracy(top10_b, pop_cnt, n_tr_tot, n_i)
            ba_b["NDCG@10_check"] = round(float(np.mean(n10_b)), 4)
            ba_ds["models"]["ML_Exact_Both"] = ba_b
            uv_ba["ML_Exact_Both"] = uvs_b

            d_ac = cf_ds["repeat_and_slist"]["ACT_R"]["best_d"]
            top10_a, n10_a = get_actr_top10_gts(te_b["eval_seqs"], n_i, d_ac, max_history=50)
            ba_a, uvs_a = compute_beyond_accuracy(top10_a, pop_cnt, n_tr_tot, n_i)
            ba_a["NDCG@10_check"] = round(float(np.mean(n10_a)), 4)
            ba_ds["models"]["ACT-R"] = ba_a
            uv_ba["ACT-R"] = uvs_a

            gam_h = cf_ds["repeat_and_slist"]["TALE_ML_plus_ACTR"]["best_gamma"]
            A_te = build_actr_log1p_sparse_custom(te_b["eval_seqs"], n_i, d_actr=d_ac, max_history=50)
            top10_h, n10_h = get_top10_and_vec(
                pre_te, inf_te, n_i, reg, beta, "ML_Exact", cb["tau_train"], cb["shape"], "Both", cb["tau_q"], True, actr_sp=A_te, w_actr=gam_h
            )
            ba_h, uvs_h = compute_beyond_accuracy(top10_h, pop_cnt, n_tr_tot, n_i)
            ba_h["NDCG@10_check"] = round(float(np.mean(n10_h)), 4)
            ba_ds["models"]["TALE_ML_plus_ACTR"] = ba_h
            uv_ba["TALE_ML_plus_ACTR"] = uvs_h
            ba_ds["hyb_arp_reduction_vs_actr_pct"] = round((ba_a["ARP@10"] - ba_h["ARP@10"]) / max(ba_a["ARP@10"], 1e-6) * 100.0, 2)

        for met in ("LT@10", "ARP@10", "Nov@10"):
            ba_ds["stats_ML_vs_Exp"][met] = paired_stats_v11(uv_ba["ML_Exact"][met], uv_ba["Pure_Exp"][met])
        sec_out["beyond_accuracy"][ds_name] = ba_ds
        print(f"  [M5a Beyond-Acc] Exp ARP={ba_ds['models']['Pure_Exp']['ARP@10']:.1f} ML ARP={ba_ds['models']['ML_Exact']['ARP@10']:.1f} (d={ba_ds['stats_ML_vs_Exp']['ARP@10']['rel_pct']:+.2f}%)", flush=True)

        # ------------------------------------------------------------------
        # M5b: User Heterogeneity + FSQ Categories + Stratified Subgroups (GTS_90)
        # ------------------------------------------------------------------
        ust_val = compute_user_temporal_stats(val_b["eval_seqs"])
        ust_te = compute_user_temporal_stats(te_b["eval_seqs"])
        q_val = assign_quartiles(ust_val["med_gap"])
        q_te = assign_quartiles(ust_te["med_gap"])

        # Evaluate ML_Exact (Train-Only, using validated tau_inf from cf_ds) across 18 configs for quartile routing
        tau_inf_tr = cf_ds["train_only"]["ML_Exact"]["tau_inf"]
        X_pos_v_1 = build_X_pos(inf_val, n_i, None if tau_inf_tr == "inf" else float(tau_inf_tr))
        X_pos_t_1 = build_X_pos(inf_te, n_i, None if tau_inf_tr == "inf" else float(tau_inf_tr))
        ml_cfgs = [(t, a) for t in TAU_GRID_6[ds_name] for a in (0.30, 0.55, 0.80)]
        val_mat = np.zeros((len(ml_cfgs), inf_val["n_users"]), dtype=np.float64)
        W_flat_v = None
        for ci, (tc_v, ac_v) in enumerate(ml_cfgs):
            if tc_v is None and W_flat_v is not None:
                W_hv = W_flat_v
            else:
                W_hv = solve_W_matrix(pre_val, n_i, reg, beta, eval_kernel_v11(pre_val["src_dt"], tc_v, "ML_Exact", ac_v))
                if tc_v is None:
                    W_flat_v = W_hv
            rv = eval_from_W(W_hv, n_i, {"q": X_pos_v_1}, inf_val["test_target"], seen_csr=seen_val, eval_masked=eval_msk, eval_unmasked=eval_unm)
            val_mat[ci] = rv["q"][prim_key][1]
        del W_flat_v

        q_info, needed_ci = [], set()
        for qid in range(4):
            vm = (q_val == qid)
            means = val_mat[:, vm].mean(axis=1)
            bci = int(np.argmax(means))
            needed_ci.add(bci)
            q_info.append({"quartile": f"Q{qid+1}", "n_test": int(np.sum(q_te == qid)), "best_ci": bci, "tau": ml_cfgs[bci][0], "alpha": ml_cfgs[bci][1]})
        glb_ci = int(np.argmax(val_mat.mean(axis=1)))
        needed_ci.add(glb_ci)

        te_mat = {}
        W_flat_t = None
        for ci in sorted(needed_ci):
            tc_v, ac_v = ml_cfgs[ci]
            if tc_v is None and W_flat_t is not None:
                W_ht = W_flat_t
            else:
                W_ht = solve_W_matrix(pre_te, n_i, reg, beta, eval_kernel_v11(pre_te["src_dt"], tc_v, "ML_Exact", ac_v))
                if tc_v is None:
                    W_flat_t = W_ht
            rt = eval_from_W(W_ht, n_i, {"q": X_pos_t_1}, inf_te["test_target"], seen_csr=seen_te, eval_masked=eval_msk, eval_unmasked=eval_unm)
            te_mat[ci] = rt["q"][prim_key][1]
        del W_flat_t

        glb_vec = te_mat[glb_ci]
        adapt_vec = np.zeros_like(glb_vec)
        for qid, qi in enumerate(q_info):
            tm = (q_te == qid)
            adapt_vec[tm] = te_mat[qi["best_ci"]][tm]
            qi["test_global"] = round(float(np.mean(glb_vec[tm])), 4)
            qi["test_qopt"] = round(float(np.mean(te_mat[qi["best_ci"]][tm])), 4)
        het_stat = paired_stats_v11(adapt_vec, glb_vec)

        # Compute exact test per-user NDCG@10 for Exp & ML in Train-Only and Both
        c_ex_tr, c_ml_tr = cf_ds["train_only"]["Pure_Exp"], cf_ds["train_only"]["ML_Exact"]
        c_ex_bo, c_ml_bo = cf_ds["both"]["Pure_Exp"], cf_ds["both"]["ML_Exact"]
        _, v_ex_tr = get_top10_and_vec(pre_te, inf_te, n_i, reg, beta, "Pure_Exp", c_ex_tr["tau_train"], None, "Train-Only", c_ex_tr["tau_inf"], eval_unm, seen_csr=seen_te)
        _, v_ml_tr = get_top10_and_vec(pre_te, inf_te, n_i, reg, beta, "ML_Exact", c_ml_tr["tau_train"], c_ml_tr["shape"], "Train-Only", c_ml_tr["tau_inf"], eval_unm, seen_csr=seen_te)
        _, v_ex_bo = get_top10_and_vec(pre_te, inf_te, n_i, reg, beta, "Pure_Exp", c_ex_bo["tau_train"], None, "Both", c_ex_bo["tau_q"], eval_unm, seen_csr=seen_te)
        _, v_ml_bo = get_top10_and_vec(pre_te, inf_te, n_i, reg, beta, "ML_Exact", c_ml_bo["tau_train"], c_ml_bo["shape"], "Both", c_ml_bo["tau_q"], eval_unm, seen_csr=seen_te)

        gain_tr = v_ml_tr - v_ex_tr
        sp_res = {}
        for fn, fv in (
            ("hill_xi", ust_te["hill_xi"]),
            ("tail_ratio_log10", ust_te["tail_ratio"]),
            ("median_gap_log10", np.where(ust_te["med_gap"] > 0, np.log10(np.maximum(ust_te["med_gap"], 1e-12)), np.nan)),
        ):
            msk = ~np.isnan(fv)
            if int(np.sum(msk)) >= 30 and np.std(fv[msk]) > 0:
                sp_res[fn] = bootstrap_spearman(fv[msk], gain_tr[msk], n_boot=2000, seed=42)

        sec_out["user_heterogeneity"][ds_name] = {
            "global_opt": {"tau": ml_cfgs[glb_ci][0], "alpha": ml_cfgs[glb_ci][1], "NDCG@10": round(float(np.mean(glb_vec)), 4)},
            "q_adapt_NDCG@10": round(float(np.mean(adapt_vec)), 4),
            "adapt_vs_global": het_stat,
            "quartiles": q_info,
            "spearman_tr": sp_res,
        }
        print(f"  [M5b User-Het] Glb={np.mean(glb_vec):.3f} Q-Adapt={np.mean(adapt_vec):.3f} (p={het_stat['p_ttest']:.3g}) | rho_xi={sp_res.get('hill_xi',{}).get('spearman_rho')}", flush=True)

        # FSQ Venue Categories (GTS_90 1,916 targets)
        if ds_name == "Foursquare-TKY":
            X_short_t_ex = build_X_pos(inf_te, n_i, 1.0)
            W_ex = solve_W_matrix(pre_te, n_i, reg, beta, eval_kernel_v11(pre_te["src_dt"], c_ex_tr["tau_train"], "Pure_Exp", None))
            W_ml = solve_W_matrix(pre_te, n_i, reg, beta, eval_kernel_v11(pre_te["src_dt"], c_ml_tr["tau_train"], "ML_Exact", c_ml_tr["shape"]))
            v_ex_sh = eval_from_W(W_ex, n_i, {"q": X_short_t_ex}, inf_te["test_target"], eval_unmasked=True)["q"]["unmasked"][1]
            v_ml_sh = eval_from_W(W_ml, n_i, {"q": X_short_t_ex}, inf_te["test_target"], eval_unmasked=True)["q"]["unmasked"][1]
            del W_ex, W_ml

            macro_groups = {}
            for u, seq in enumerate(te_b["eval_seqs"]):
                tgt_it = seq[-1][1]
                raw_cat = idx2rawcat.get(tgt_it, "UNKNOWN")
                macro_groups.setdefault(map_fsq_macro_category(raw_cat), []).append(u)
            cat_out = {}
            p_sh, p_tr_c, p_bo_c = {}, {}, {}
            for mc, us in sorted(macro_groups.items(), key=lambda kv: -len(kv[1])):
                us_a = np.asarray(us, dtype=np.int32)
                st_sh = paired_stats_v11(v_ml_sh[us_a], v_ex_sh[us_a])
                st_tr = paired_stats_v11(v_ml_tr[us_a], v_ex_tr[us_a])
                st_bo = paired_stats_v11(v_ml_bo[us_a], v_ex_bo[us_a])
                cat_out[mc] = {
                    "n": int(len(us_a)),
                    "exp_short": round(float(np.mean(v_ex_sh[us_a])), 2),
                    "ml_short": round(float(np.mean(v_ml_sh[us_a])), 2),
                    "short_diff": st_sh,
                    "tr_diff": st_tr,
                    "both_diff": st_bo,
                }
                p_sh[mc] = st_sh["p_ttest"]
                p_tr_c[mc] = st_tr["p_ttest"]
                p_bo_c[mc] = st_bo["p_ttest"]
            for h_dict, h_key in ((holm_correction(p_sh), "short_diff"), (holm_correction(p_tr_c), "tr_diff"), (holm_correction(p_bo_c), "both_diff")):
                for mc, pv in h_dict.items():
                    cat_out[mc][h_key]["p_holm6"] = float(pv)
            sec_out["fsq_venue_categories"] = cat_out

        # Stratified subgroups (Sports, FSQ-TKY, Gowalla) under GTS_90
        if ds_name in ("Amazon_Sports", "Foursquare-TKY", "Gowalla"):
            gaps_te = np.array([(s[-1][0] - s[-2][0]) / 86400.0 for s in te_b["eval_seqs"]], dtype=np.float64)
            is_rep_te = np.array([s[-1][1] in {x[1] for x in s[:-1]} for s in te_b["eval_seqs"]], dtype=bool)
            tgt_p_te = np.array([pop_cnt[s[-1][1]] for s in te_b["eval_seqs"]], dtype=np.float64)
            q50_p, q85_p = np.percentile(tgt_p_te, [50, 85])
            strata = {}
            if ds_name == "Amazon_Sports":
                strata["Zero Gap (dt=0)"] = np.where(gaps_te <= 0)[0]
                pos_idx = np.where(gaps_te > 0)[0]
                pq = np.percentile(gaps_te[pos_idx], [33.33, 66.67])
                strata["Pos Short Gap"] = pos_idx[gaps_te[pos_idx] <= pq[0]]
                strata["Pos Med Gap"] = pos_idx[(gaps_te[pos_idx] > pq[0]) & (gaps_te[pos_idx] <= pq[1])]
                strata["Pos Long Gap"] = pos_idx[gaps_te[pos_idx] > pq[1]]
            else:
                gq = assign_quartiles(gaps_te)
                for qid, lbl in enumerate(("Gap Q1 (Short)", "Gap Q2 (Medium)", "Gap Q3 (Long)", "Gap Q4 (Very Long)")):
                    strata[lbl] = np.where(gq == qid)[0]
                strata["Pop Long-Tail 50%"] = np.where(tgt_p_te <= q50_p)[0]
                strata["Pop Mid 35%"] = np.where((tgt_p_te > q50_p) & (tgt_p_te <= q85_p))[0]
                strata["Pop Head 15%"] = np.where(tgt_p_te > q85_p)[0]
                strata["Novel Target"] = np.where(~is_rep_te)[0]
                strata["Repeat Target"] = np.where(is_rep_te)[0]
            s_out = {}
            for sname, sidx in strata.items():
                s_out[sname] = {
                    "n": int(len(sidx)),
                    "train_only": paired_stats_v11(v_ml_tr[sidx], v_ex_tr[sidx]),
                    "both": paired_stats_v11(v_ml_bo[sidx], v_ex_bo[sidx]),
                }
            sec_out["stratified_subgroups"][ds_name] = s_out

        # ------------------------------------------------------------------
        # M5c: Periodic Modulation & 3-Regime Shuffled_TS under GTS_90
        # ------------------------------------------------------------------
        tau_ml_tr = c_ml_tr["tau_train"]
        shp_ml_tr = c_ml_tr["shape"]
        tau_inf_m = c_ml_tr["tau_inf"]
        osc_variants = {
            "No_Osc": None,
            "Full_Osc": {"periods": [1.0, 7.0], "betas": [0.25, 0.25], "kappa": 2.5, "env": False},
            "Envelope_Only": {"periods": [1.0, 7.0], "betas": [0.25, 0.25], "kappa": 2.5, "env": True},
            "Single_1d": {"periods": [1.0], "betas": [0.35], "kappa": 2.5, "env": False},
            "Single_7d": {"periods": [7.0], "betas": [0.35], "kappa": 2.5, "env": False},
            "Rand1": {"periods": [1.37, 5.13], "betas": [0.25, 0.25], "kappa": 2.5, "env": False},
            "Rand2": {"periods": [0.63, 9.41], "betas": [0.25, 0.25], "kappa": 2.5, "env": False},
            "Rand3": {"periods": [1.73, 4.29], "betas": [0.25, 0.25], "kappa": 2.5, "env": False},
        }
        w_base_te = eval_kernel_v11(pre_te["src_dt"], tau_ml_tr, "ML_Exact", shp_ml_tr)
        osc_vecs = {}
        osc_means = {}
        for oname, ocfg in osc_variants.items():
            if ocfg is None:
                w_o = w_base_te
            else:
                w_o = (w_base_te * damped_osc_factor(pre_te["src_dt"], ocfg["periods"], ocfg["betas"], ocfg["kappa"], ocfg["env"])).astype(np.float32)
            W_ho = solve_W_matrix(pre_te, n_i, reg, beta, w_o)
            ro = eval_from_W(W_ho, n_i, {"q": X_pos_t_1}, inf_te["test_target"], seen_csr=seen_te, eval_masked=eval_msk, eval_unmasked=eval_unm)
            del W_ho
            osc_vecs[oname] = ro["q"][prim_key][1]
            osc_means[oname] = round(float(np.mean(osc_vecs[oname])), 3)
        rand_avg = (osc_vecs["Rand1"] + osc_vecs["Rand2"] + osc_vecs["Rand3"]) / 3.0
        osc_means["Random_Per"] = round(float(np.mean(rand_avg)), 3)

        # Validation beta sweep on temporal val
        w_base_val = eval_kernel_v11(pre_val["src_dt"], tau_ml_tr, "ML_Exact", shp_ml_tr)
        best_beta_osc, best_beta_v = 0.0, -1.0
        for bo_val in (0.0, 0.05, 0.15, 0.25, 0.50):
            w_ov = w_base_val if bo_val == 0.0 else (w_base_val * damped_osc_factor(pre_val["src_dt"], [1.0, 7.0], [bo_val, bo_val], 2.5, False)).astype(np.float32)
            W_hov = solve_W_matrix(pre_val, n_i, reg, beta, w_ov)
            rov = eval_from_W(W_hov, n_i, {"q": X_pos_v_1}, inf_val["test_target"], seen_csr=seen_val, eval_masked=eval_msk, eval_unmasked=eval_unm)
            del W_hov
            sc_v = rov["q"][prim_key][0]["NDCG@10"]
            if sc_v > best_beta_v:
                best_beta_v, best_beta_osc = sc_v, bo_val

        # Shuffled_TS 3-regime under GTS_90 (shuffle strictly within training prefixes!)
        rng_sh = np.random.default_rng(42)
        def _shuf_bundle(bnd):
            out_tr, out_ev = [], []
            for seq in bnd["train_seqs"]:
                tr = seq[:-1]
                if len(tr) >= 3:
                    ts = np.array([x[0] for x in tr], dtype=np.float64)
                    g = np.diff(ts)
                    rng_sh.shuffle(g)
                    nts = np.concatenate([[ts[0]], ts[0] + np.cumsum(g)])
                    out_tr.append([(float(nts[k]), tr[k][1]) for k in range(len(tr))] + [seq[-1]])
                else:
                    out_tr.append(list(seq))
            rng_sh2 = np.random.default_rng(42)
            for seq in bnd["eval_seqs"]:
                tr = seq[:-1]
                if len(tr) >= 3:
                    ts = np.array([x[0] for x in tr], dtype=np.float64)
                    g = np.diff(ts)
                    rng_sh2.shuffle(g)
                    nts = np.concatenate([[ts[0]], ts[0] + np.cumsum(g)])
                    out_ev.append([(float(nts[k]), tr[k][1]) for k in range(len(tr))] + [seq[-1]])
                else:
                    out_ev.append(list(seq))
            return {"train_seqs": out_tr, "eval_seqs": out_ev}

        sh_bnd = _shuf_bundle(te_b)
        pre_sh, inf_sh = prepare_bundle_arrays(sh_bnd, win_days, max_seq_len=50)
        # 1) Shuffled Train-Only
        w_sh_tr = eval_kernel_v11(pre_sh["src_dt"], tau_ml_tr, "ML_Exact", shp_ml_tr)
        W_sh_tr = solve_W_matrix(pre_sh, n_i, reg, beta, w_sh_tr)
        r_sh_tr = eval_from_W(W_sh_tr, n_i, {"q": X_pos_t_1}, inf_te["test_target"], seen_csr=seen_te, eval_masked=eval_msk, eval_unmasked=eval_unm)["q"][prim_key][1]
        del W_sh_tr
        # 2) Shuffled Inference-Only (ML_Exact inf-only cfg)
        cio = cf_ds["inference_only"]["ML_Exact"]
        p_tr_io = None if cio["tau_pos_tr"] == "inf" else float(cio["tau_pos_tr"])
        w_p_io = np.ones_like(pre_te["src_pos"], dtype=np.float32) if p_tr_io is None else np.exp(-pre_te["src_pos"] / p_tr_io).astype(np.float32)
        W_io = solve_W_matrix(pre_te, n_i, reg, beta, w_p_io)
        v_io_unsh = eval_from_W(W_io, n_i, {"q": build_X_rt(inf_te, n_i, "ML_Exact", cio["tau_q"], cio["shape"])}, inf_te["test_target"], seen_csr=seen_te, eval_masked=eval_msk, eval_unmasked=eval_unm)["q"][prim_key][1]
        v_io_shuf = eval_from_W(W_io, n_i, {"q": build_X_rt(inf_sh, n_i, "ML_Exact", cio["tau_q"], cio["shape"])}, inf_sh["test_target"], seen_csr=seen_te, eval_masked=eval_msk, eval_unmasked=eval_unm)["q"][prim_key][1]
        del W_io
        # 3) Shuffled Both
        w_sh_bo = eval_kernel_v11(pre_sh["src_dt"], c_ml_bo["tau_train"], "ML_Exact", c_ml_bo["shape"])
        W_sh_bo = solve_W_matrix(pre_sh, n_i, reg, beta, w_sh_bo)
        r_sh_bo = eval_from_W(W_sh_bo, n_i, {"q": build_X_rt(inf_sh, n_i, "ML_Exact", c_ml_bo["tau_q"], c_ml_bo["shape"])}, inf_sh["test_target"], seen_csr=seen_te, eval_masked=eval_msk, eval_unmasked=eval_unm)["q"][prim_key][1]
        del W_sh_bo

        sec_out["periodic_and_shuffled_ts"][ds_name] = {
            "val_best_beta": best_beta_osc,
            "means": osc_means,
            "full_vs_no": paired_stats_v11(osc_vecs["Full_Osc"], osc_vecs["No_Osc"]),
            "full_vs_env": paired_stats_v11(osc_vecs["Full_Osc"], osc_vecs["Envelope_Only"]),
            "shuffled_ts": {
                "Train-Only": paired_stats_v11(r_sh_tr, v_ml_tr),
                "Inference-Only": paired_stats_v11(v_io_shuf, v_io_unsh),
                "Both": paired_stats_v11(r_sh_bo, v_ml_bo),
            },
        }
        print(f"  [M5c Osc/Shuf] No_Osc={osc_means['No_Osc']:.3f} Full={osc_means['Full_Osc']:.3f} val_beta*={best_beta_osc} | Shuf_Tr={sec_out['periodic_and_shuffled_ts'][ds_name]['shuffled_ts']['Train-Only']['abs_diff']:+.3f}", flush=True)

        # ------------------------------------------------------------------
        # M5d: Dual-Branch Closed-Form on GTS_90 (5 standard datasets)
        # ------------------------------------------------------------------
        if ds_name in ("MovieLens-1M", "KuaiRec", "Amazon_Toys", "Amazon_Beauty", "Amazon_Sports"):
            bp = get_base_params(ds_name)
            fv = build_cf_features(val_b["eval_seqs"], n_i, W=15, H=35, use_target_tnow=False)
            ft = build_cf_features(te_b["eval_seqs"], n_i, W=15, H=35, use_target_tnow=False)
            pos_tr_v = np.exp(-fv["prof_dj_tr"] / bp["tau_pos_tr"])
            pos_te_v = np.exp(-(fv["prof_dj_te"] - 1.0) / bp["tau_pos_tr"])
            pos_sh_v = np.exp(-(fv["prof_dj_te"] - 1.0) / bp["tau_short"])
            pos_p_v = np.exp(-fv["pair_dj"] / bp["tau_pos_pair"])
            best_db_v, best_db_cfg = -1.0, None
            for s_t in (1.0, 3.0, 10.0, 30.0):
                for alp in (0.30, 0.55, 0.80):
                    k_tr = eval_kernel_v11(fv["prof_dt_tr"], s_t * fv["tau0"], "ML_Exact", alp)
                    k_te = eval_kernel_v11(fv["prof_dt_te"], s_t * fv["tau0"], "ML_Exact", alp)
                    k_p = eval_kernel_v11(fv["pair_dt"], (2.0 / 3.0) * s_t * fv["tau0"], "ML_Exact", alp)
                    Pv, tv = invert_gram_fast(k_tr * pos_tr_v, fv, bp["l2_base"])
                    mv, _ = eval_cf_batched(Pv, tv, k_te * pos_te_v, k_p * pos_p_v, fv, d_mix=bp["dir_mix"], p_gam=bp["pop_gam"], w_te_short=k_te * pos_sh_v, b_loc=bp["beta_loc"], row_exp=bp["row_exp"], col_exp=bp["col_exp"])
                    del Pv
                    if mv["NDCG@10"] > best_db_v:
                        best_db_v, best_db_cfg = mv["NDCG@10"], (s_t, alp)
            s_t, alp = best_db_cfg
            pos_tr_t = np.exp(-ft["prof_dj_tr"] / bp["tau_pos_tr"])
            pos_te_t = np.exp(-(ft["prof_dj_te"] - 1.0) / bp["tau_pos_tr"])
            pos_sh_t = np.exp(-(ft["prof_dj_te"] - 1.0) / bp["tau_short"])
            pos_p_t = np.exp(-ft["pair_dj"] / bp["tau_pos_pair"])
            k_tr = eval_kernel_v11(ft["prof_dt_tr"], s_t * ft["tau0"], "ML_Exact", alp)
            k_te = eval_kernel_v11(ft["prof_dt_te"], s_t * ft["tau0"], "ML_Exact", alp)
            k_p = eval_kernel_v11(ft["pair_dt"], (2.0 / 3.0) * s_t * ft["tau0"], "ML_Exact", alp)
            Pt, tt = invert_gram_fast(k_tr * pos_tr_t, ft, bp["l2_base"])
            mt, _ = eval_cf_batched(Pt, tt, k_te * pos_te_t, k_p * pos_p_t, ft, d_mix=bp["dir_mix"], p_gam=bp["pop_gam"], w_te_short=k_te * pos_sh_t, b_loc=bp["beta_loc"], row_exp=bp["row_exp"], col_exp=bp["col_exp"])
            del Pt, fv, ft
            sec_out["dual_branch"][ds_name] = {
                "best_cfg": {"s_tau": s_t, "alpha": alp},
                "dual_branch_GTS90": mt,
                "single_target_GTS90_ML": cf_ds["train_only"]["ML_Exact"]["NDCG@10"],
                "single_target_GTS90_Best": max(cf_ds["train_only"][k]["NDCG@10"] for k in cf_ds["train_only"]),
            }
            print(f"  [M5d Dual-Branch] Dual={mt['NDCG@10']:.3f} vs Single-ML={cf_ds['train_only']['ML_Exact']['NDCG@10']:.3f}", flush=True)

        # ------------------------------------------------------------------
        # M8: Dataset Structural Feature Profile
        # ------------------------------------------------------------------
        pre_gaps = []
        tot_pre_len = 0
        drop_L50 = 0
        for seq in te_b["train_seqs"]:
            tr = seq[:-1]
            tot_pre_len += len(tr)
            drop_L50 += max(0, len(tr) - 50)
            ts = np.array([x[0] for x in tr], dtype=np.float64) / 86400.0
            d = np.diff(ts)
            d = d[d > 0]
            if len(d) > 0:
                pre_gaps.append(d)
        all_pg = np.concatenate(pre_gaps)
        p50_g, p90_g = float(np.median(all_pg)), float(np.percentile(all_pg, 90))
        loo_m = v11_cf["splits"]["LOO"][ds_name]["meta"]
        sec_out["dataset_profiles"][ds_name] = {
            "repeat_pct": meta["repeat_pct"],
            "cold_target_pct": meta["cold_target_pct"],
            "same_ts_pct": meta["same_ts_pct"],
            "median_pre_gap_d": round(p50_g, 4),
            "p90_pre_gap_d": round(p90_g, 2),
            "burst_p90_over_p50": round(p90_g / max(p50_g, 1e-6), 1),
            "pct_dropped_L50": round(100.0 * drop_L50 / max(tot_pre_len, 1), 2),
            "gts90_target_gap_d": meta["median_gap_days"],
            "loo_target_gap_d": loo_m["median_gap_days"],
            "horizon_lift_const_pp": round(cf_ds["train_only"]["Constant"]["NDCG@10"] - cf_ds["both"]["Constant"]["NDCG@10"], 2),
            "ml_minus_exp_tr_pp": cf_ds["stats"]["train_only"]["ML_Exact_vs_Pure_Exp"]["abs_diff"],
            "ml_minus_exp_bo_pp": cf_ds["stats"]["both"]["ML_Exact_vs_Pure_Exp"]["abs_diff"],
        }

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        sec_out["_done_datasets"].append(ds_name)
        if save_cb is not None:
            save_cb()

    # Apply Holm families F4 for Secondary Suite
    # F4_beyond_m7 (ARP@10)
    arp_p = {ds: sec_out["beyond_accuracy"][ds]["stats_ML_vs_Exp"]["ARP@10"]["p_ttest"] for ds in DATASETS}
    for ds, pv in holm_correction(arp_p).items():
        sec_out["beyond_accuracy"][ds]["stats_ML_vs_Exp"]["ARP@10"]["p_ttest_holm7"] = float(pv)
    # F4_het_m7
    het_p = {ds: sec_out["user_heterogeneity"][ds]["adapt_vs_global"]["p_ttest"] for ds in DATASETS}
    for ds, pv in holm_correction(het_p).items():
        sec_out["user_heterogeneity"][ds]["adapt_vs_global"]["p_ttest_holm7"] = float(pv)
    # F4_osc_m7 & F4_shuf_m7
    for cmp_o in ("full_vs_no", "full_vs_env"):
        om = {ds: sec_out["periodic_and_shuffled_ts"][ds][cmp_o]["p_ttest"] for ds in DATASETS}
        for ds, pv in holm_correction(om).items():
            sec_out["periodic_and_shuffled_ts"][ds][cmp_o]["p_ttest_holm7"] = float(pv)
    for reg_s in ("Train-Only", "Inference-Only", "Both"):
        sm = {ds: sec_out["periodic_and_shuffled_ts"][ds]["shuffled_ts"][reg_s]["p_ttest"] for ds in DATASETS}
        for ds, pv in holm_correction(sm).items():
            sec_out["periodic_and_shuffled_ts"][ds]["shuffled_ts"][reg_s]["p_ttest_holm7"] = float(pv)

    return sec_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", nargs="+", default=["lmax", "secondary"])
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--overwrite", action="store_true", default=False)
    args = parser.parse_args()

    t_all = time.time()
    ra_8k = json.load(open(os.path.join(P0_RES_DIR, "route_a_tale_8kernels_results.json"), encoding="utf-8"))

    out = {"protocol": "V11_Lmax_and_Secondary_GTS90", "lmax": {}, "secondary": {}}
    if (not args.overwrite) and os.path.exists(OUT_JSON):
        try:
            out = json.load(open(OUT_JSON, encoding="utf-8"))
        except Exception:
            pass
    out.setdefault("lmax", {})
    out.setdefault("secondary", {})

    def _save():
        out["total_elapsed_sec"] = round(time.time() - t_all, 2)
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)

    v11_cf = json.load(open(V11_CF_JSON, encoding="utf-8"))

    if "lmax" in args.parts:
        for ds_name in args.datasets:
            if (not args.overwrite) and ds_name in out["lmax"]:
                print(f"  [Skip L_max] {ds_name} already completed", flush=True)
                continue
            print("\n" + "=" * 80)
            print(f"V11 M3 L_max SENSITIVITY (GTS_90): {ds_name}")
            print("=" * 80, flush=True)
            v11_cf_ds = v11_cf.get("splits", {}).get("GTS_90", {}).get(ds_name)
            out["lmax"][ds_name] = run_lmax_for_dataset(ds_name, ra_8k[ds_name]["base_tale_cfg"], v11_cf_ds=v11_cf_ds)
            _save()

        # Apply F1_lmax Holm (7 datasets per L_max)
        for L_key in ("20", "50", "200", "Full"):
            for reg_k in ("train_only_ML_vs_Exp", "both_ML_vs_Exp"):
                pm = {ds: out["lmax"][ds]["by_Lmax"][L_key]["stats"][reg_k]["p_ttest"] for ds in out["lmax"] if L_key in out["lmax"][ds].get("by_Lmax", {})}
                if len(pm) >= 2:
                    for ds, pv in holm_correction(pm).items():
                        out["lmax"][ds]["by_Lmax"][L_key]["stats"][reg_k]["p_ttest_holm7"] = float(pv)
        _save()

    if "secondary" in args.parts:
        out["secondary"] = run_secondary_gts90(v11_cf, ra_8k, sec_out=out.get("secondary"), save_cb=_save)
        _save()

    print(f"\nALL V11 LMAX + SECONDARY GTS_90 EXPERIMENTS COMPLETE in {time.time() - t_all:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
