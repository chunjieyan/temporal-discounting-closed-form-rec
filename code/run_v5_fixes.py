"""
V5 Fast Vectorized Fix Suite (必改 1-5 & 建议 4 Controls):
  V5-1: Slow positional decay control (tau_inf in [1, 2, 5, 10, 20, 50, 100, inf])
        across (a) ML_Exact S, (b) Pure_Exp S, and (c) discrete positional S (baseline & co-tuned)
        on Foursquare-TKY & Gowalla (Unmasked & Masked), isolating long-memory horizon vs real-time lags.
  V5-2: Re-run Table 12 (Stratified) & Table 14 (FSQ 121->6 Categories) under Both (Fair tau_tr)
        + compute Pure_Exp Locked-tau_tr Both on FSQ & Gowalla (exact reconciliation for Table 10).
  V5-3: Reconcile Table 6 (L_max in {50, 100, 200}) with Table 10 under Both (Fair tau_tr)
        for Pure_Exp_9tau, ML_Exact, and TALE_Clipped (verifying exact match at L_max=50).
  V5-4: Recompute Table 15 Beyond-Accuracy metrics on FSQ & Gowalla for ACT-R (d*=0.05)
        and TALE_FairBoth + ACT-R (d*=0.05), plus FairBoth Pure_Exp/ML_Exact reference.

Optimizations (mathematically identical to v4_helpers):
  - hybrid_gpu_chol_cpu_inv for |I| > 10,000 (~27% faster Cholesky+inverse)
  - C-contiguous W_np = P_np @ K via GPU row chunks with immediate freeing of P_np & K_dense_g (no WDDM thrash)
  - Vertically stacked multi-query (X_1; ...; X_K) @ W_np reads 1.47 GB W_np ONCE per user batch (~10x faster val sweeps)
  - Unmasked-only single topk on val sweeps (skips masking + second topk)
  - Incremental checkpoint saving per dataset
"""
import os
import gc
import time
import json
import numpy as np
import scipy.sparse as sp
import torch

from core import (
    P0_RES_DIR,
    eval_temporal_kernel,
    load_dataset,
    build_val_sequences,
    paired_stat_test,
    holm_correction,
    _csr_to_torch_gpu,
)
from run_e1_closed_form import compute_causal_trend_counts
from run_a2_tale_kernels_complete import hybrid_gpu_chol_cpu_inv
from run_v3_part1_experiments import (
    preextract_tale_pairs_with_pos,
    free_gram,
    preextract_inf_data,
    build_X_inf_fast,
    map_fsq_macro_category,
    load_fsq_item_categories,
)
from v4_helpers import (
    _metrics_from_topk20,
    _score_gpu_batch,
    prebuild_seen_batches,
    get_tale_top10_safe,
)
from run_v3_part2_widened_grid_and_osc import get_tau_grids
from run_v3_part2_p03_repeat_baselines import build_actr_log1p_sparse
from run_v3_part3_beyond_accuracy import get_actr_top10, compute_beyond_accuracy
from run_v4_part1_fair_exp_and_const import stratify_bins


def fit_and_build_W_fast(pre, num_items, reg_weight, beta, w_src_raw, src_cnt_beta=None, w_tgt_pre=None, gpu_thresh=10000):
    """
    Fit exact TALE (S^T S + reg I)^{-1} (S^T T) and return (W_np, W_g), freeing P and K immediately
    so GPU VRAM never overflows into WDDM shared memory on large catalogs (Gowalla 19,175 items).
    """
    if abs(beta) > 1e-12:
        scb = np.power(pre["src_cnt"], beta) if src_cnt_beta is None else src_cnt_beta
        w_src = (w_src_raw * scb).astype(np.float32, copy=False)
        w_tgt = np.power(pre["tgt_cnt"], beta).astype(np.float32, copy=False) if w_tgt_pre is None else w_tgt_pre
    else:
        w_src = w_src_raw.astype(np.float32, copy=False)
        w_tgt = np.ones_like(pre["tgt_cnt"], dtype=np.float32)

    S = sp.csr_matrix(
        (w_src, (pre["src_rows"], pre["src_cols"])),
        shape=(pre["idx_count"], num_items),
        dtype=np.float32,
    )
    T = sp.csr_matrix(
        (w_tgt, (pre["tgt_rows"], pre["tgt_cols"])),
        shape=(pre["idx_count"], num_items),
        dtype=np.float32,
    )
    G = (S.T @ S).toarray()
    G[np.arange(num_items), np.arange(num_items)] += np.float32(reg_weight)
    K_sp = (S.T @ T).tocsr()
    del S, T

    if torch.cuda.is_available() and num_items <= gpu_thresh:
        G_t = torch.from_numpy(G).to(device="cuda", dtype=torch.float32)
        del G
        L_t = torch.linalg.cholesky(G_t)
        del G_t
        P_g = torch.cholesky_inverse(L_t)
        del L_t
        K_dense_g = torch.from_numpy(K_sp.toarray().astype(np.float32, copy=False)).to("cuda")
        del K_sp
        W_g = torch.mm(P_g, K_dense_g)
        del P_g, K_dense_g
        return None, W_g

    P_np = hybrid_gpu_chol_cpu_inv(G)
    del G
    if torch.cuda.is_available():
        K_dense_g = torch.empty((num_items, num_items), device="cuda", dtype=torch.float32)
        for c0 in range(0, num_items, 2048):
            c1 = min(num_items, c0 + 2048)
            K_dense_g[c0:c1] = torch.from_numpy(K_sp[c0:c1].toarray().astype(np.float32, copy=False)).to("cuda")
        del K_sp
        W_np = np.empty((num_items, num_items), dtype=np.float32)
        for r0 in range(0, num_items, 1024):
            r1 = min(num_items, r0 + 1024)
            p_c = torch.from_numpy(P_np[r0:r1]).to("cuda", dtype=torch.float32)
            W_np[r0:r1] = torch.mm(p_c, K_dense_g).cpu().numpy()
            del p_c
        del P_np, K_dense_g
        torch.cuda.empty_cache()
        return W_np, None

    W_np = np.ascontiguousarray((K_sp.T @ P_np).T, dtype=np.float32)
    del P_np, K_sp
    return W_np, None


def eval_W_single(W_np, W_g, X_inf, tgt, seen_sets, num_items, eval_unmasked=True, compute_masked=True, seen_batches=None):
    """Evaluate single X_inf against (W_np or W_g); skips masked topk when compute_masked=False."""
    n_u = X_inf.shape[0]
    b_u = 1500 if num_items > 10000 else 3000
    if compute_masked and seen_batches is None:
        seen_batches = prebuild_seen_batches(seen_sets, b_u)

    mn10 = np.zeros(n_u, dtype=np.float64)
    mr10 = np.zeros(n_u, dtype=np.float64)
    un10 = np.zeros(n_u, dtype=np.float64) if eval_unmasked else None
    ur10 = np.zeros(n_u, dtype=np.float64) if eval_unmasked else None

    for bi, u0 in enumerate(range(0, n_u, b_u)):
        u1 = min(n_u, u0 + b_u)
        tgt_sub = tgt[u0:u1, None]
        if W_g is not None:
            Xb_g = _csr_to_torch_gpu(X_inf[u0:u1])
            sub_g = torch.sparse.mm(Xb_g, W_g)
            del Xb_g
        else:
            sub_cpu = (X_inf[u0:u1] @ W_np).astype(np.float32, copy=False)
            sub_g = torch.from_numpy(sub_cpu).to("cuda")
            del sub_cpu
        if compute_masked:
            mr_np, mc_np = seen_batches[bi]
            (r10m, n10m, _, _), un_res = _score_gpu_batch(sub_g, tgt_sub, mr_np, mc_np, eval_unmasked)
            mr10[u0:u1], mn10[u0:u1] = r10m, n10m
            if eval_unmasked:
                ur10[u0:u1], un10[u0:u1] = un_res[0], un_res[1]
        elif eval_unmasked:
            _, tk_u = torch.topk(sub_g, 20, dim=1)
            r10u, n10u, _, _ = _metrics_from_topk20(tk_u.cpu().numpy(), tgt_sub)
            del tk_u
            ur10[u0:u1], un10[u0:u1] = r10u, n10u
        del sub_g
    return (mn10, mr10), (un10, ur10)


def eval_W_multi_stacked(W_np, W_g, X_map, tgt, seen_sets, num_items, compute_masked=False, seen_batches=None):
    """
    Evaluate K query matrices sharing the same W matrix.
    For CPU-resident W_np (Gowalla 1.47 GB), stacks [X_1[u0:u1]; ...; X_K[u0:u1]] per user slice
    so W_np is streamed from RAM ONLY ONCE across all K queries!
    """
    keys = list(X_map.keys())
    n_u = tgt.shape[0]
    if W_g is not None:
        out = {}
        for k in keys:
            Xk = X_map[k][0] if isinstance(X_map[k], tuple) else X_map[k]
            (mn, mr), (un, ur) = eval_W_single(W_np, W_g, Xk, tgt, seen_sets, num_items, eval_unmasked=True, compute_masked=compute_masked, seen_batches=seen_batches)
            res = {"Unmasked_NDCG10": round(float(np.mean(un)), 4), "Unmasked_Recall10": round(float(np.mean(ur)), 4)}
            if compute_masked:
                res["Masked_NDCG10"] = round(float(np.mean(mn)), 4)
                res["Masked_Recall10"] = round(float(np.mean(mr)), 4)
            out[k] = (res, un)
        return out

    # CPU-resident W_np: stream W_np once per user chunk across all K matrices!
    K = len(keys)
    b_u = 300 if K >= 6 else 600
    if compute_masked and seen_batches is None:
        seen_batches = prebuild_seen_batches(seen_sets, b_u)

    un_arr = {k: np.zeros(n_u, dtype=np.float64) for k in keys}
    ur_arr = {k: np.zeros(n_u, dtype=np.float64) for k in keys}
    mn_arr = {k: np.zeros(n_u, dtype=np.float64) for k in keys} if compute_masked else None
    mr_arr = {k: np.zeros(n_u, dtype=np.float64) for k in keys} if compute_masked else None
    X_list = [X_map[k][0] if isinstance(X_map[k], tuple) else X_map[k] for k in keys]

    for bi, u0 in enumerate(range(0, n_u, b_u)):
        u1 = min(n_u, u0 + b_u)
        m = u1 - u0
        tgt_sub = tgt[u0:u1, None]
        X_stk = sp.vstack([Xk[u0:u1] for Xk in X_list], format="csr")
        S_stk = (X_stk @ W_np).astype(np.float32, copy=False)
        del X_stk
        for ki, k in enumerate(keys):
            sub_g = torch.from_numpy(S_stk[ki * m : (ki + 1) * m]).to("cuda")
            if compute_masked:
                mr_np, mc_np = seen_batches[bi]
                (r10m, n10m, _, _), (r10u, n10u, _, _) = _score_gpu_batch(sub_g, tgt_sub, mr_np, mc_np, eval_unmasked=True)
                mr_arr[k][u0:u1], mn_arr[k][u0:u1] = r10m, n10m
                ur_arr[k][u0:u1], un_arr[k][u0:u1] = r10u, n10u
            else:
                _, tk_u = torch.topk(sub_g, 20, dim=1)
                r10u, n10u, _, _ = _metrics_from_topk20(tk_u.cpu().numpy(), tgt_sub)
                del tk_u
                ur_arr[k][u0:u1], un_arr[k][u0:u1] = r10u, n10u
            del sub_g
        del S_stk

    out = {}
    for k in keys:
        res = {"Unmasked_NDCG10": round(float(np.mean(un_arr[k])), 4), "Unmasked_Recall10": round(float(np.mean(ur_arr[k])), 4)}
        if compute_masked:
            res["Masked_NDCG10"] = round(float(np.mean(mn_arr[k])), 4)
            res["Masked_Recall10"] = round(float(np.mean(mr_arr[k])), 4)
        out[k] = (res, un_arr[k])
    return out


def build_X_inf_pos_vec(inf_pre, num_items, tau_inf):
    """Vectorized positional query matrix; tau_inf=None applies flat w=1.0 across active window."""
    if tau_inf is None:
        w = np.ones_like(inf_pre["inf_pos"], dtype=np.float32)
    else:
        w = np.exp(-inf_pre["inf_pos"] / max(float(tau_inf), 1e-9)).astype(np.float32)
    return sp.csr_matrix((w, (inf_pre["inf_u"], inf_pre["inf_i"])), shape=(inf_pre["n_users"], num_items), dtype=np.float32)


def free_W(W_np, W_g):
    del W_np, W_g
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def run_v5_all():
    t0_all = time.time()
    ra_8k = json.load(open(os.path.join(P0_RES_DIR, "route_a_tale_8kernels_results.json"), encoding="utf-8"))
    v4_p1 = json.load(open(os.path.join(P0_RES_DIR, "v4_part1_fair_exp_results.json"), encoding="utf-8"))
    v4_p2 = json.load(open(os.path.join(P0_RES_DIR, "v4_part2_controls_results.json"), encoding="utf-8"))

    out_path = os.path.join(P0_RES_DIR, "v5_fixes_results.json")
    out = {
        "v5_1_slow_positional_control": {},
        "v5_2_both_fair_strat_and_categories": {},
        "v5_2_pure_exp_locked_both": {},
        "v5_3_lmax_fairboth_reconciled": {},
        "v5_4_beyond_accuracy_d005": {},
        "elapsed_sec": 0.0,
    }
    if os.path.exists(out_path):
        try:
            saved = json.load(open(out_path, encoding="utf-8"))
            for k in out:
                if k in saved and isinstance(saved[k], dict):
                    out[k].update(saved[k])
        except Exception:
            pass

    tau_inf_grid = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, None]
    tau_inf_labels = ["1", "2", "5", "10", "20", "50", "100", "inf"]

    for ds in ("Foursquare-TKY", "Gowalla"):
        if ds in out["v5_4_beyond_accuracy_d005"]:
            print(f"[Skip] {ds} already completed in {out_path}", flush=True)
            continue

        t_ds = time.time()
        print("\n" + "=" * 78)
        print(f"V5 SUITE: {ds}")
        print("=" * 78, flush=True)

        seqs, n_u, n_i = load_dataset(ds)
        val_seqs = build_val_sequences(seqs)
        base_cfg = ra_8k[ds]["base_tale_cfg"]
        reg = float(base_cfg["reg_weight"])
        beta = float(base_cfg["beta"])
        tau_inf_base = float(base_cfg["tau_inf"])
        win_days = float(base_cfg["window_days"])
        tau0 = float(base_cfg["tau0"])
        _, exp_9 = get_tau_grids(ds, tau0, True)
        exp_9 = [float(x) for x in exp_9]

        tc_te = compute_causal_trend_counts(seqs, window_days=win_days)
        tc_val = compute_causal_trend_counts(val_seqs, window_days=win_days)
        pre_te = preextract_tale_pairs_with_pos(seqs, 50, tc_te)
        pre_val = preextract_tale_pairs_with_pos(val_seqs, 50, tc_val)
        scb_val = np.power(pre_val["src_cnt"], beta).astype(np.float32)
        wt_val = np.power(pre_val["tgt_cnt"], beta).astype(np.float32)
        scb_te = np.power(pre_te["src_cnt"], beta).astype(np.float32)
        wt_te = np.power(pre_te["tgt_cnt"], beta).astype(np.float32)

        inf_te = preextract_inf_data(seqs, 50)
        inf_val = preextract_inf_data(val_seqs, 50)
        tgt_val, seen_val = inf_val["test_target"], inf_val["seen_sets"]
        tgt_te, seen_te = inf_te["test_target"], inf_te["seen_sets"]
        bu = 1500 if n_i > 10000 else 3000
        seen_bt = prebuild_seen_batches(seen_te, bu)
        seen_bt_300 = prebuild_seen_batches(seen_te, 300 if n_i > 10000 else bu)

        X_pos_val_map = {lbl: build_X_inf_pos_vec(inf_val, n_i, ti) for lbl, ti in zip(tau_inf_labels, tau_inf_grid)}
        X_pos_te_map = {lbl: build_X_inf_pos_vec(inf_te, n_i, ti) for lbl, ti in zip(tau_inf_labels, tau_inf_grid)}

        # ==================================================================
        # V5-2b: Both (Locked Pure_Exp tau_tr=10) & FairBoth per-user vectors
        # ==================================================================
        fb_cfgs = v4_p1["table9_mobility_both_fair_tautr"][ds]
        fair_both_per_user = {}

        # Locked Pure_Exp (tau_tr = 10.0 from Train-Only)
        tau_pe_tr_locked = float(v4_p1["exp9_curves_and_constant"][ds]["pure_exp_9_summary"]["unmasked"]["best_cfg"]["tau_train"])
        X_exp9_val_map = {str(tq): build_X_inf_fast(inf_val, n_i, "realtime", tq, "Pure_Exp", None)[0] for tq in exp_9}
        wv_pel = eval_temporal_kernel(pre_val["src_dt"], tau_pe_tr_locked, "Pure_Exp", None)
        Wv_np, Wv_g = fit_and_build_W_fast(pre_val, n_i, reg, beta, wv_pel, scb_val, wt_val)
        vr_pel = eval_W_multi_stacked(Wv_np, Wv_g, X_exp9_val_map, tgt_val, seen_val, n_i, compute_masked=False)
        free_W(Wv_np, Wv_g)
        best_tq_l = max(exp_9, key=lambda tq: vr_pel[str(tq)][0]["Unmasked_NDCG10"])
        best_vu_l = vr_pel[str(best_tq_l)][0]["Unmasked_NDCG10"]

        wt_pel = eval_temporal_kernel(pre_te["src_dt"], tau_pe_tr_locked, "Pure_Exp", None)
        Wt_np, Wt_g = fit_and_build_W_fast(pre_te, n_i, reg, beta, wt_pel, scb_te, wt_te)
        Xt_pel = build_X_inf_fast(inf_te, n_i, "realtime", best_tq_l, "Pure_Exp", None)[0]
        _, (un_pel, ur_pel) = eval_W_single(Wt_np, Wt_g, Xt_pel, tgt_te, seen_te, n_i, True, False)
        free_W(Wt_np, Wt_g)
        pure_exp_locked_both = {
            "tau_train": tau_pe_tr_locked,
            "tau_q": best_tq_l,
            "val_NDCG10": round(best_vu_l, 4),
            "NDCG@10": round(float(np.mean(un_pel)), 4),
            "Recall@10": round(float(np.mean(ur_pel)), 4),
        }
        out["v5_2_pure_exp_locked_both"][ds] = pure_exp_locked_both
        print(f"  [V5-2 Locked Pure_Exp Both] tau_tr={tau_pe_tr_locked}, tau_q={best_tq_l} -> val={best_vu_l:.3f}, test N@10={pure_exp_locked_both['NDCG@10']:.4f}", flush=True)

        for kn in ("Pure_Exp", "TALE_Clipped", "ML_Exact", "Log_Decay"):
            cfg = fb_cfgs[kn]["cfg"]
            wt = eval_temporal_kernel(pre_te["src_dt"], cfg["tau_train"], kn, cfg.get("param"))
            Wt_np, Wt_g = fit_and_build_W_fast(pre_te, n_i, reg, beta, wt, scb_te, wt_te)
            Xt_fb = build_X_inf_fast(inf_te, n_i, "realtime", cfg["tau_q"], kn, cfg.get("param"))[0]
            _, (un_fb, _) = eval_W_single(Wt_np, Wt_g, Xt_fb, tgt_te, seen_te, n_i, True, False)
            free_W(Wt_np, Wt_g)
            fair_both_per_user[kn] = un_fb
            exp_mean = float(fb_cfgs[kn]["NDCG@10"])
            assert abs(float(np.mean(un_fb)) - exp_mean) < 1e-3, f"{ds} {kn} FairBoth mismatch: {np.mean(un_fb)} vs {exp_mean}"

        # Reference real-time vectors for paired Wilcoxon in V5-1
        inf_ml_cfg = v4_p1["table9_p01_9tau"][ds]["unmasked"]["summary"]["Inference-Only"]["ML_Exact"]["cfg"]
        w_inf_ml = np.exp(-(pre_te["src_pos"] - 1.0) / max(tau_inf_base, 1e-9))
        Wi_np, Wi_g = fit_and_build_W_fast(pre_te, n_i, reg, beta, w_inf_ml, scb_te, wt_te)
        X_inf_ml = build_X_inf_fast(inf_te, n_i, "realtime", inf_ml_cfg["tau_q"], "ML_Exact", inf_ml_cfg["param"])[0]
        _, (un_inf_only_ml, _) = eval_W_single(Wi_np, Wi_g, X_inf_ml, tgt_te, seen_te, n_i, True, False)
        free_W(Wi_np, Wi_g)
        assert abs(float(np.mean(un_inf_only_ml)) - v4_p1["table9_p01_9tau"][ds]["unmasked"]["summary"]["Inference-Only"]["ML_Exact"]["NDCG@10"]) < 1e-3

        lb_ml_cfg = v4_p1["table9_p01_9tau"][ds]["unmasked"]["summary"]["Both"]["ML_Exact"]["cfg"]
        wt_lb = eval_temporal_kernel(pre_te["src_dt"], lb_ml_cfg["tau_train"], "ML_Exact", lb_ml_cfg["param"])
        Wl_np, Wl_g = fit_and_build_W_fast(pre_te, n_i, reg, beta, wt_lb, scb_te, wt_te)
        X_lb_ml = build_X_inf_fast(inf_te, n_i, "realtime", lb_ml_cfg["tau_q"], "ML_Exact", lb_ml_cfg["param"])[0]
        _, (un_locked_both_ml, _) = eval_W_single(Wl_np, Wl_g, X_lb_ml, tgt_te, seen_te, n_i, True, False)
        free_W(Wl_np, Wl_g)

        # ==================================================================
        # V5-1: Slow Positional Decay Control (必改 4)
        # ==================================================================
        v51 = {}
        ml_tr_cfg = ra_8k[ds]["unmasked_results"]["ML_Exact"]["best_cfg"]
        train_specs = [
            ("ML_TrainOnly_S", eval_temporal_kernel(pre_val["src_dt"], ml_tr_cfg["tau_train"], "ML_Exact", ml_tr_cfg["param"]),
             eval_temporal_kernel(pre_te["src_dt"], ml_tr_cfg["tau_train"], "ML_Exact", ml_tr_cfg["param"])),
            ("ML_FairBoth_S", eval_temporal_kernel(pre_val["src_dt"], fb_cfgs["ML_Exact"]["cfg"]["tau_train"], "ML_Exact", fb_cfgs["ML_Exact"]["cfg"]["param"]),
             eval_temporal_kernel(pre_te["src_dt"], fb_cfgs["ML_Exact"]["cfg"]["tau_train"], "ML_Exact", fb_cfgs["ML_Exact"]["cfg"]["param"])),
            ("PureExp_10d_S", eval_temporal_kernel(pre_val["src_dt"], tau_pe_tr_locked, "Pure_Exp", None),
             eval_temporal_kernel(pre_te["src_dt"], tau_pe_tr_locked, "Pure_Exp", None)),
            ("PureExp_Fair_S", eval_temporal_kernel(pre_val["src_dt"], fb_cfgs["Pure_Exp"]["cfg"]["tau_train"], "Pure_Exp", None),
             eval_temporal_kernel(pre_te["src_dt"], fb_cfgs["Pure_Exp"]["cfg"]["tau_train"], "Pure_Exp", None)),
            ("Pos_Base_S", np.exp(-(pre_val["src_pos"] - 1.0) / max(tau_inf_base, 1e-9)),
             np.exp(-(pre_te["src_pos"] - 1.0) / max(tau_inf_base, 1e-9))),
        ]
        for sname, w_v, w_t in train_specs:
            Wv_np, Wv_g = fit_and_build_W_fast(pre_val, n_i, reg, beta, w_v, scb_val, wt_val)
            val_res = eval_W_multi_stacked(Wv_np, Wv_g, X_pos_val_map, tgt_val, seen_val, n_i, compute_masked=False)
            free_W(Wv_np, Wv_g)

            Wt_np, Wt_g = fit_and_build_W_fast(pre_te, n_i, reg, beta, w_t, scb_te, wt_te)
            te_res = eval_W_multi_stacked(
                Wt_np, Wt_g, X_pos_te_map, tgt_te, seen_te, n_i, compute_masked=True,
                seen_batches=(seen_bt if n_i <= 10000 else seen_bt_300),
            )
            free_W(Wt_np, Wt_g)

            best_lbl = max(tau_inf_labels, key=lambda l: val_res[l][0]["Unmasked_NDCG10"])
            best_te_vec = te_res[best_lbl][1]
            cmp = {
                "vs_Realtime_InfOnly_ML": paired_stat_test(best_te_vec, un_inf_only_ml),
                "vs_Realtime_LockedBoth_ML": paired_stat_test(best_te_vec, un_locked_both_ml),
                "vs_Realtime_FairBoth_ML": paired_stat_test(best_te_vec, fair_both_per_user["ML_Exact"]),
            }
            v51[sname] = {
                "val_curve": {l: val_res[l][0]["Unmasked_NDCG10"] for l in tau_inf_labels},
                "test_curve": {l: te_res[l][0] for l in tau_inf_labels},
                "val_best_tau_inf": best_lbl,
                "val_best_test": te_res[best_lbl][0],
                "comparisons": cmp,
            }
            print(
                f"  [V5-1 {sname:14s}] val_best tau_inf={best_lbl:>3s} -> Unm N@10={te_res[best_lbl][0]['Unmasked_NDCG10']:.3f} "
                f"(inf={te_res['inf'][0]['Unmasked_NDCG10']:.3f}, base={te_res[str(int(tau_inf_base))][0]['Unmasked_NDCG10']:.3f}) | "
                f"vs FairBoth_ML={cmp['vs_Realtime_FairBoth_ML']['abs_diff']:+.3f} (p={cmp['vs_Realtime_FairBoth_ML']['p_wilcoxon']:.2e})",
                flush=True,
            )

        # (c2) Pure Both-Positional grid: tune (tau_pos_tr, tau_pos_inf) over tau_inf_grid x tau_inf_grid
        best_bp_v, best_bp_pair = -1.0, None
        for tptr_lbl, tptr_val in zip(tau_inf_labels, tau_inf_grid):
            wv_p = np.ones_like(pre_val["src_pos"]) if tptr_val is None else np.exp(-(pre_val["src_pos"] - 1.0) / max(tptr_val, 1e-9))
            Wv_np, Wv_g = fit_and_build_W_fast(pre_val, n_i, reg, beta, wv_p, scb_val, wt_val)
            vr = eval_W_multi_stacked(Wv_np, Wv_g, X_pos_val_map, tgt_val, seen_val, n_i, compute_masked=False)
            free_W(Wv_np, Wv_g)
            for l in tau_inf_labels:
                if vr[l][0]["Unmasked_NDCG10"] > best_bp_v:
                    best_bp_v = vr[l][0]["Unmasked_NDCG10"]
                    best_bp_pair = (tptr_lbl, tptr_val, l)

        tptr_lbl, tptr_val, tpinf_lbl = best_bp_pair
        wt_p = np.ones_like(pre_te["src_pos"]) if tptr_val is None else np.exp(-(pre_te["src_pos"] - 1.0) / max(tptr_val, 1e-9))
        Wt_np, Wt_g = fit_and_build_W_fast(pre_te, n_i, reg, beta, wt_p, scb_te, wt_te)
        (mn_bp, _), (un_bp, ur_bp) = eval_W_single(Wt_np, Wt_g, X_pos_te_map[tpinf_lbl], tgt_te, seen_te, n_i, True, True, seen_batches=seen_bt)
        free_W(Wt_np, Wt_g)
        cmp_bp = {
            "vs_Realtime_InfOnly_ML": paired_stat_test(un_bp, un_inf_only_ml),
            "vs_Realtime_FairBoth_ML": paired_stat_test(un_bp, fair_both_per_user["ML_Exact"]),
            "vs_Realtime_FairBoth_PureExp": paired_stat_test(un_bp, fair_both_per_user["Pure_Exp"]),
        }
        v51["Both_Positional_CoTuned"] = {
            "best_tau_pos_tr": tptr_lbl,
            "best_tau_pos_inf": tpinf_lbl,
            "val_NDCG10": round(best_bp_v, 4),
            "Unmasked_NDCG10": round(float(np.mean(un_bp)), 4),
            "Unmasked_Recall10": round(float(np.mean(ur_bp)), 4),
            "Masked_NDCG10": round(float(np.mean(mn_bp)), 4),
            "comparisons": cmp_bp,
        }
        out["v5_1_slow_positional_control"][ds] = v51
        print(
            f"  [V5-1 Both-Positional CoTuned] best=({tptr_lbl}, {tpinf_lbl}) val={best_bp_v:.3f} -> "
            f"Unm N@10={np.mean(un_bp):.4f} R@10={np.mean(ur_bp):.4f} | "
            f"vs FairBoth_ML={cmp_bp['vs_Realtime_FairBoth_ML']['abs_diff']:+.3f} (p={cmp_bp['vs_Realtime_FairBoth_ML']['p_wilcoxon']:.2e})",
            flush=True,
        )

        # ==================================================================
        # V5-2: Stratified & FSQ Category under Both (Fair tau_tr) (必改 2)
        # ==================================================================
        gaps_d = np.zeros(n_u, dtype=np.float64)
        item_pop = np.zeros(n_i, dtype=np.int32)
        tgt_items = np.zeros(n_u, dtype=np.int32)
        is_rep_tgt = np.zeros(n_u, dtype=np.int32)
        for u, s in enumerate(seqs):
            tr = s[:-1]
            gaps_d[u] = max(0.0, (s[-1][0] - tr[-1][0]) / 86400.0)
            tgt_items[u] = s[-1][1]
            seen_u = set()
            for _, it in tr:
                item_pop[it] += 1
                seen_u.add(it)
            is_rep_tgt[u] = 1 if tgt_items[u] in seen_u else 0
        tgt_pop = item_pop[tgt_items]

        ml_fb = fair_both_per_user["ML_Exact"]
        ex_fb = fair_both_per_user["Pure_Exp"]
        cl_fb = fair_both_per_user["TALE_Clipped"]
        q_g = np.percentile(gaps_d, [0, 25, 50, 75, 100])
        qp = np.percentile(tgt_pop, [0, 50, 85, 100])
        strat_fb = {
            "by_time_gap": stratify_bins(ml_fb, ex_fb, cl_fb, gaps_d, ["Q1_Short", "Q2_Med", "Q3_Long", "Q4_VeryLong"], [q_g[0], q_g[1], q_g[2], q_g[3], q_g[4] + 1.0]),
            "by_target_popularity": stratify_bins(ml_fb, ex_fb, cl_fb, tgt_pop, ["Long_Tail_50pct", "Mid_35pct", "Head_15pct"], [qp[0], max(qp[1], qp[0] + 1), max(qp[2], qp[1] + 1), qp[3] + 1]),
            "by_repeat_status": stratify_bins(ml_fb, ex_fb, cl_fb, is_rep_tgt, ["Novel_Target", "Repeat_Target"], [0, 1, 2]),
        }
        w_rep = (
            strat_fb["by_repeat_status"]["Novel_Target"]["n_users"] * strat_fb["by_repeat_status"]["Novel_Target"]["ML_minus_Exp9"]
            + strat_fb["by_repeat_status"]["Repeat_Target"]["n_users"] * strat_fb["by_repeat_status"]["Repeat_Target"]["ML_minus_Exp9"]
        ) / n_u
        assert abs(w_rep - float(np.mean(ml_fb - ex_fb))) < 1e-3

        ds_v52 = {"stratified_fair_both": strat_fb, "fair_both_overall_diff_ml_minus_exp9": round(float(np.mean(ml_fb - ex_fb)), 4)}

        if ds == "Foursquare-TKY":
            idx2rawcat = load_fsq_item_categories()
            macro_groups, fine_groups = {}, {}
            for u, seq in enumerate(seqs):
                tr = seq[:-1]
                tgt_it = seq[-1][1]
                raw_cat = idx2rawcat.get(tgt_it, "UNKNOWN")
                macro = map_fsq_macro_category(raw_cat)
                seen_ts = [x[0] for x in tr if x[1] == tgt_it]
                is_rep = len(seen_ts) > 0
                revisit_gap = (seq[-1][0] - seen_ts[-1]) / 86400.0 if is_rep else np.nan
                macro_groups.setdefault(macro, []).append((u, is_rep, revisit_gap, raw_cat))
                fine_groups.setdefault(raw_cat, []).append((u, is_rep, revisit_gap))

            lg_fb = fair_both_per_user["Log_Decay"]
            macro_fb, p_ml, p_lg = {}, {}, {}
            for macro, rows in sorted(macro_groups.items(), key=lambda kv: -len(kv[1])):
                us = np.array([r[0] for r in rows], dtype=np.int32)
                st_ml = paired_stat_test(ml_fb[us], ex_fb[us])
                st_lg = paired_stat_test(lg_fb[us], ex_fb[us])
                p_ml[macro] = st_ml["p_wilcoxon"]
                p_lg[macro] = st_lg["p_wilcoxon"]
                macro_fb[macro] = {
                    "n_users": int(len(us)),
                    "Exp9_FairBoth": round(float(np.mean(ex_fb[us])), 4),
                    "ML_FairBoth": round(float(np.mean(ml_fb[us])), 4),
                    "Log_FairBoth": round(float(np.mean(lg_fb[us])), 4),
                    "ML_minus_Exp9": st_ml,
                    "Log_minus_Exp9": st_lg,
                }
            ph_ml = holm_correction(p_ml)
            ph_lg = holm_correction(p_lg)
            for mk in macro_fb:
                macro_fb[mk]["ML_minus_Exp9"]["p_holm_6"] = ph_ml[mk]
                macro_fb[mk]["Log_minus_Exp9"]["p_holm_6"] = ph_lg[mk]

            w_ex_fb = sum(v["n_users"] * v["Exp9_FairBoth"] for v in macro_fb.values()) / n_u
            w_ml_fb = sum(v["n_users"] * v["ML_FairBoth"] for v in macro_fb.values()) / n_u
            assert abs(w_ex_fb - float(np.mean(ex_fb))) < 1e-3
            assert abs(w_ml_fb - float(np.mean(ml_fb))) < 1e-3

            fine_fb, pf_ml = {}, {}
            for fcat, rows in sorted(fine_groups.items(), key=lambda kv: -len(kv[1])):
                if len(rows) < 15:
                    continue
                us = np.array([r[0] for r in rows], dtype=np.int32)
                st_f = paired_stat_test(ml_fb[us], ex_fb[us])
                pf_ml[fcat] = st_f["p_wilcoxon"]
                fine_fb[fcat] = {"n_users": int(len(us)), "ML_minus_Exp9": st_f["abs_diff"], "p_wilcoxon": st_f["p_wilcoxon"]}
            ph_f = holm_correction(pf_ml)
            for fc in fine_fb:
                fine_fb[fc]["p_holm"] = ph_f[fc]

            ds_v52["fsq_categories_fair_both"] = {
                "weighted_exp9_fairboth": round(w_ex_fb, 4),
                "weighted_ml_fairboth": round(w_ml_fb, 4),
                "macro_categories": macro_fb,
                "fine_categories_n15plus": fine_fb,
            }
            print("  [V5-2 FSQ FairBoth Categories] weighted Exp9={:.4f} -> ML={:.4f} ({:+.4f})".format(w_ex_fb, w_ml_fb, w_ml_fb - w_ex_fb), flush=True)
        out["v5_2_both_fair_strat_and_categories"][ds] = ds_v52
        out["elapsed_sec"] = round(time.time() - t0_all, 2)
        with open(out_path, "w", encoding="utf-8") as fw:
            json.dump(out, fw, indent=2, ensure_ascii=False)
        print(f"  >>> Saved V5-1 & V5-2 checkpoint ({time.time()-t_ds:.1f}s)", flush=True)

        # ==================================================================
        # V5-4: Beyond-Accuracy for d*=0.05 ACT-R & TALE_FairBoth+ACT-R (建议 4)
        # ==================================================================
        if ds not in out["v5_4_beyond_accuracy_d005"]:
            pop_cnt = np.zeros(n_i, dtype=np.float64)
            n_tr_total = 0
            for seq in seqs:
                for _, it in seq[:-1]:
                    pop_cnt[it] += 1.0
                    n_tr_total += 1

            ba_out = {}
            d_star = float(v4_p2["stage2a_actr_d_and_hybrids"][ds]["best_d"])
            w_star = float(v4_p2["stage2a_actr_d_and_hybrids"][ds]["hybrid_results"]["d_star"]["hybrids"]["TALE_ML_FairBoth+ACTR"]["best_w_actr"])

            t10_a, n10_a = get_actr_top10(seqs, n_i, d_actr=d_star)
            ba_a, _ = compute_beyond_accuracy(t10_a, pop_cnt, n_tr_total, n_i)
            ba_a["NDCG@10_check"] = round(n10_a, 4)
            ba_a["d_actr"] = d_star
            ba_out["ACT-R_BLA_d005"] = ba_a

            A_te = build_actr_log1p_sparse(seqs, n_i, d_actr=d_star)
            ml_fb_cfg = fb_cfgs["ML_Exact"]["cfg"]
            t10_h, n10_h = get_tale_top10_safe(
                seqs, n_i, reg, ml_fb_cfg["tau_train"], "ML_Exact", ml_fb_cfg["param"], beta, tau_inf_base, tc_te, pre_te,
                mask_seen=False, inf_mode="Both", tau_inf_real=ml_fb_cfg["tau_q"], alpha_inf_real=ml_fb_cfg["param"],
                actr_sp=A_te, w_actr=w_star,
            )
            ba_h, _ = compute_beyond_accuracy(t10_h, pop_cnt, n_tr_total, n_i)
            ba_h["NDCG@10_check"] = round(n10_h, 4)
            ba_h["d_actr"] = d_star
            ba_h["w_actr"] = w_star
            ba_out["TALE_FairBoth+ACTR_d005"] = ba_h

            for kn in ("Pure_Exp", "ML_Exact"):
                cfg = fb_cfgs[kn]["cfg"]
                t10_k, n10_k = get_tale_top10_safe(
                    seqs, n_i, reg, cfg["tau_train"], kn, cfg.get("param"), beta, tau_inf_base, tc_te, pre_te,
                    mask_seen=False, inf_mode="Both", tau_inf_real=cfg["tau_q"], alpha_inf_real=cfg.get("param"),
                )
                ba_k, _ = compute_beyond_accuracy(t10_k, pop_cnt, n_tr_total, n_i)
                ba_k["NDCG@10_check"] = round(n10_k, 4)
                ba_out[f"{kn}_FairBoth"] = ba_k

            out["v5_4_beyond_accuracy_d005"][ds] = ba_out
            print(
                f"  [V5-4 Beyond-Acc] ACT-R(d={d_star}): N@10={ba_a['NDCG@10_check']:.2f} Cov={ba_a['Cov@10_pct']:.2f} LT={ba_a['LT@10_pct']:.2f} ARP={ba_a['ARP@10']:.2f} | "
                f"FairBoth+ACTR(w={w_star}): N@10={ba_h['NDCG@10_check']:.2f} Cov={ba_h['Cov@10_pct']:.2f} LT={ba_h['LT@10_pct']:.2f} ARP={ba_h['ARP@10']:.2f}",
                flush=True,
            )
            out["elapsed_sec"] = round(time.time() - t0_all, 2)
            with open(out_path, "w", encoding="utf-8") as fw:
                json.dump(out, fw, indent=2, ensure_ascii=False)

        # Free ALL L=50 pair matrices and inference maps BEFORE building L=100 / L=200!
        lmax_out = {
            "50": {
                kn: {
                    "Unmasked_NDCG10": round(float(fb_cfgs[kn]["NDCG@10"]), 4),
                    "Unmasked_Recall10": round(float(fb_cfgs[kn]["Recall@10"]), 4),
                    "cfg": fb_cfgs[kn]["cfg"],
                }
                for kn in ("Pure_Exp", "ML_Exact", "TALE_Clipped")
            }
        }
        print(
            f"  [V5-3 L= 50 FairBoth] Exp9={lmax_out['50']['Pure_Exp']['Unmasked_NDCG10']:.2f} | "
            f"ML={lmax_out['50']['ML_Exact']['Unmasked_NDCG10']:.2f} | Clip={lmax_out['50']['TALE_Clipped']['Unmasked_NDCG10']:.2f}",
            flush=True,
        )
        del pre_val, pre_te, scb_val, wt_val, scb_te, wt_te
        del X_pos_val_map, X_pos_te_map, X_exp9_val_map, fair_both_per_user
        gc.collect()

        # ==================================================================
        # V5-3: Reconcile L_max in {100, 200} under FairBoth (Sequential Val -> Free -> Test!)
        # ==================================================================
        for L in (100, 200):
            # Phase A: Validation only (so pre_te_L is NOT in memory simultaneously!)
            pre_val_L = preextract_tale_pairs_with_pos(val_seqs, L, tc_val)
            scb_vL = np.power(pre_val_L["src_cnt"], beta).astype(np.float32)
            wt_vL = np.power(pre_val_L["tgt_cnt"], beta).astype(np.float32)
            inf_val_L = preextract_inf_data(val_seqs, L)
            best_cfgs_L = {}
            for kn in ("Pure_Exp", "ML_Exact", "TALE_Clipped"):
                param = None if kn == "Pure_Exp" else float(ra_8k[ds]["unmasked_results"][kn]["best_cfg"]["param"])
                X_val_k_map = {str(tq): build_X_inf_fast(inf_val_L, n_i, "realtime", tq, kn, param)[0] for tq in exp_9}
                taus_search = ([2.5, 10.0, 50.0, 250.0] if n_i > 10000 else exp_9) if kn == "Pure_Exp" else ([2.5, 10.0, 50.0] if n_i > 10000 else [0.5, 2.5, 10.0, 50.0])
                best_v, best_c = -1.0, None
                for tt in taus_search:
                    wv = eval_temporal_kernel(pre_val_L["src_dt"], tt, kn, param)
                    Wv_np, Wv_g = fit_and_build_W_fast(pre_val_L, n_i, reg, beta, wv, scb_vL, wt_vL)
                    vr_k = eval_W_multi_stacked(Wv_np, Wv_g, X_val_k_map, inf_val_L["test_target"], inf_val_L["seen_sets"], n_i, compute_masked=False)
                    free_W(Wv_np, Wv_g)
                    for tq in exp_9:
                        sc = vr_k[str(tq)][0]["Unmasked_NDCG10"]
                        if sc > best_v:
                            best_v = sc
                            best_c = {"tau_train": tt, "tau_q": tq, "param": param, "val_NDCG10": round(sc, 4)}
                del X_val_k_map
                best_cfgs_L[kn] = (best_c, param)
            del pre_val_L, scb_vL, wt_vL, inf_val_L
            gc.collect()

            # Phase B: Test only!
            pre_te_L = preextract_tale_pairs_with_pos(seqs, L, tc_te)
            scb_tL = np.power(pre_te_L["src_cnt"], beta).astype(np.float32)
            wt_tL = np.power(pre_te_L["tgt_cnt"], beta).astype(np.float32)
            inf_te_L = preextract_inf_data(seqs, L)
            seen_bt_L = prebuild_seen_batches(inf_te_L["seen_sets"], bu)
            l_entry = {}
            for kn in ("Pure_Exp", "ML_Exact", "TALE_Clipped"):
                best_c, param = best_cfgs_L[kn]
                wt = eval_temporal_kernel(pre_te_L["src_dt"], best_c["tau_train"], kn, param)
                Wt_np, Wt_g = fit_and_build_W_fast(pre_te_L, n_i, reg, beta, wt, scb_tL, wt_tL)
                Xt = build_X_inf_fast(inf_te_L, n_i, "realtime", best_c["tau_q"], kn, param)[0]
                (mn, _), (un, ur) = eval_W_single(Wt_np, Wt_g, Xt, inf_te_L["test_target"], inf_te_L["seen_sets"], n_i, True, True, seen_batches=seen_bt_L)
                free_W(Wt_np, Wt_g)
                l_entry[kn] = {
                    "Unmasked_NDCG10": round(float(np.mean(un)), 4),
                    "Unmasked_Recall10": round(float(np.mean(ur)), 4),
                    "Masked_NDCG10": round(float(np.mean(mn)), 4),
                    "cfg": best_c,
                }
            del pre_te_L, scb_tL, wt_tL, inf_te_L, seen_bt_L
            gc.collect()

            lmax_out[str(L)] = l_entry
            print(
                f"  [V5-3 L={L:3d} FairBoth] Exp9={l_entry['Pure_Exp']['Unmasked_NDCG10']:.2f} | "
                f"ML={l_entry['ML_Exact']['Unmasked_NDCG10']:.2f} | Clip={l_entry['TALE_Clipped']['Unmasked_NDCG10']:.2f}",
                flush=True,
            )
        out["v5_3_lmax_fairboth_reconciled"][ds] = lmax_out

        # Save final checkpoint per dataset
        out["elapsed_sec"] = round(time.time() - t0_all, 2)
        with open(out_path, "w", encoding="utf-8") as fw:
            json.dump(out, fw, indent=2, ensure_ascii=False)
        print(f"  >>> {ds} finished & checkpoint saved in {time.time()-t_ds:.1f}s", flush=True)

    print(f"\nALL V5 FIXES COMPLETED in {out['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    run_v5_all()
