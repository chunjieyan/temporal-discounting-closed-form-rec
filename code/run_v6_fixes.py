"""
V6 Fast Chunked-GPU Revision Suite (Must-Fix 1 & Must-Fix 5):
  - V6-1a (Must-Fix 1a): Re-verify Train-Only ML_Exact vs. 9-tau Pure_Exp on
    Foursquare-TKY & Gowalla (Unmasked) under the widened tau_inf grid
    {1, 2, 5, 10, 20, 50, 100, inf}, across:
      (1) Locked Train-Only S (ML_Exact tau_tr=2.5,alpha=0.55 vs Pure_Exp tau_tr=10)
      (2) Jointly re-tuned primary grid (ML 3x3 x 8 vs Pure_Exp 9 x 8)
      (3) Jointly re-tuned fair-horizon grid (ML tau_tr up to 50d: 15 x 8 vs Pure_Exp 9 x 8)
  - V6-1b (Must-Fix 1b): Run 9-tau Pure_Exp (and ML_Exact) gap-shuffled controls
    (shuffle_user_gaps, seed=42) in Train-Only under both default tau_inf (5/2)
    and widened tau_inf*, testing Shuf vs Orig and ML(Shuf) vs Pure_Exp(Shuf).
  - V6-2 (Must-Fix 5): Complete 90% Global Temporal Split comparisons on mobility:
      (1) Co-tuned Pure_Exp_FairBoth and Locked Pure_Exp_Both vs ML_Exact_FairBoth,
          Log_Decay_FairBoth, TALE_Clipped_FairBoth (same-regime comparison!)
      (2) Paired Wilcoxon stats for TALE_Both+ACT-R vs Personal-Freq and ACT-R
          to verify the incremental contribution of TALE beyond Personal-Freq.

Performance optimization:
  - Uses GPU torch.linalg.cholesky + column-chunked torch.cholesky_solve +
    streaming GPU topk(20), eliminating CPU lapack.spotri (~10s/fit) and dense
    1.47 GB CPU W transfers (~8s/eval) while staying < 2.0 GB VRAM on 4 GB GPUs.
  - Verifies exact numerical equivalence (< 0.005 pp) against archived V5/V4 JSONs.
"""
import gc
import json
import math
import os
import time
import numpy as np
import scipy.sparse as sp
import torch

from core import (
    P0_RES_DIR,
    _csr_to_torch_gpu,
    build_val_sequences,
    eval_temporal_kernel,
    holm_correction,
    load_dataset,
    paired_stat_test,
)
from run_a3_e7_e9_e11_e13 import build_global_temporal_split
from run_e1_closed_form import compute_causal_trend_counts
from run_v3_part1_experiments import (
    build_X_inf_fast,
    preextract_inf_data,
    preextract_tale_pairs_with_pos,
)
from run_v3_part2_p03_repeat_baselines import build_actr_log1p_sparse
from run_v3_part2_widened_grid_and_osc import get_tau_grids, shuffle_user_gaps
from v4_helpers import _metrics_from_topk20


def build_X_inf_pos_vec(inf_pre, num_items, tau_inf):
    """Vectorized positional query matrix; tau_inf=None applies flat w=1.0 across window."""
    if tau_inf is None:
        w = np.ones_like(inf_pre["inf_pos"], dtype=np.float32)
    else:
        w = np.exp(-inf_pre["inf_pos"] / max(float(tau_inf), 1e-9)).astype(np.float32)
    return sp.csr_matrix(
        (w, (inf_pre["inf_u"], inf_pre["inf_i"])),
        shape=(inf_pre["n_users"], num_items),
        dtype=np.float32,
    )


def fit_and_eval_chunked_gpu(
    pre,
    num_items,
    reg_weight,
    beta,
    w_src_raw,
    X_map,
    tgt,
    scb=None,
    w_tgt=None,
    col_chunk=1024,
    gpu_direct_thresh=10000,
):
    """
    Fit TALE (S^T S + reg I)^{-1} (S^T T) via GPU Cholesky and stream exact
    Unmasked top-20 metrics across all query matrices in X_map without materializing
    a full dense W on large catalogs.
    """
    if abs(beta) > 1e-12:
        scb_use = np.power(pre["src_cnt"], beta).astype(np.float32) if scb is None else scb
        w_src = (w_src_raw * scb_use).astype(np.float32, copy=False)
        wt_use = np.power(pre["tgt_cnt"], beta).astype(np.float32) if w_tgt is None else w_tgt
    else:
        w_src = w_src_raw.astype(np.float32, copy=False)
        wt_use = np.ones_like(pre["tgt_cnt"], dtype=np.float32)

    S = sp.csr_matrix(
        (w_src, (pre["src_rows"], pre["src_cols"])),
        shape=(pre["idx_count"], num_items),
        dtype=np.float32,
    )
    T = sp.csr_matrix(
        (wt_use, (pre["tgt_rows"], pre["tgt_cols"])),
        shape=(pre["idx_count"], num_items),
        dtype=np.float32,
    )
    G = (S.T @ S).toarray()
    G[np.arange(num_items), np.arange(num_items)] += np.float32(reg_weight)
    K_csc = (S.T @ T).tocsc()
    del S, T

    keys = list(X_map.keys())
    n_u = tgt.shape[0]
    tgt_sub = tgt[:, None]
    out = {}

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for fast V6 chunked solver")

    G_t = torch.from_numpy(G).to(device="cuda", dtype=torch.float32)
    del G
    torch.linalg.cholesky(G_t, out=G_t)

    if num_items <= gpu_direct_thresh:
        K_g = torch.from_numpy(K_csc.toarray().astype(np.float32, copy=False)).to("cuda")
        del K_csc
        W_g = torch.cholesky_solve(K_g, G_t, upper=False)
        del K_g, G_t
        for k in keys:
            Xk = X_map[k]
            b_u = 3000
            n10 = np.zeros(n_u, dtype=np.float64)
            r10 = np.zeros(n_u, dtype=np.float64)
            for u0 in range(0, n_u, b_u):
                u1 = min(n_u, u0 + b_u)
                Xb_g = _csr_to_torch_gpu(Xk[u0:u1])
                sub_g = torch.sparse.mm(Xb_g, W_g)
                _, tk_u = torch.topk(sub_g, 20, dim=1)
                r10_b, n10_b, _, _ = _metrics_from_topk20(tk_u.cpu().numpy(), tgt_sub[u0:u1])
                r10[u0:u1], n10[u0:u1] = r10_b, n10_b
                del Xb_g, sub_g, tk_u
            out[k] = (
                {"Unmasked_NDCG10": round(float(np.mean(n10)), 4), "Unmasked_Recall10": round(float(np.mean(r10)), 4)},
                n10,
            )
        del W_g
        torch.cuda.empty_cache()
        return out

    # Large catalog (e.g. Gowalla 19,175): column-chunked cholesky_solve + streaming topk(20)
    X_g = {k: _csr_to_torch_gpu(X_map[k]) for k in keys}
    best_val = {k: torch.full((n_u, 20), -1e30, device="cuda", dtype=torch.float32) for k in keys}
    best_idx = {k: torch.zeros((n_u, 20), device="cuda", dtype=torch.int64) for k in keys}

    for c0 in range(0, num_items, col_chunk):
        c1 = min(num_items, c0 + col_chunk)
        k_top = min(20, c1 - c0)
        K_c = torch.from_numpy(K_csc[:, c0:c1].toarray().astype(np.float32, copy=False)).to("cuda")
        W_c = torch.cholesky_solve(K_c, G_t, upper=False)
        del K_c
        for k in keys:
            sub = torch.sparse.mm(X_g[k], W_c)
            v_c, i_c = torch.topk(sub, k_top, dim=1)
            del sub
            i_c = i_c + c0
            cat_v = torch.cat([best_val[k], v_c], dim=1)
            cat_i = torch.cat([best_idx[k], i_c], dim=1)
            top_v, sel = torch.topk(cat_v, 20, dim=1)
            best_val[k] = top_v
            best_idx[k] = torch.gather(cat_i, 1, sel)
            del v_c, i_c, cat_v, cat_i, sel
        del W_c

    del G_t, K_csc, X_g
    for k in keys:
        tk_np = best_idx[k].cpu().numpy()
        r10, n10, _, _ = _metrics_from_topk20(tk_np, tgt_sub)
        out[k] = (
            {"Unmasked_NDCG10": round(float(np.mean(n10)), 4), "Unmasked_Recall10": round(float(np.mean(r10)), 4)},
            n10,
        )
    del best_val, best_idx
    torch.cuda.empty_cache()
    gc.collect()
    return out


def eval_hybrid_chunked_gpu(
    pre,
    num_items,
    reg_weight,
    beta,
    w_src_raw,
    X_inf,
    A_log_sp,
    tgt,
    weight_actr,
    col_chunk=1024,
):
    """
    Two-pass column-chunked GPU evaluation of z-score linear hybrid
    (1 - w) * z(TALE) + w * z(ACT-R) without materializing full (N_u, N_i) score matrices.
    """
    scb_use = np.power(pre["src_cnt"], beta).astype(np.float32)
    w_src = (w_src_raw * scb_use).astype(np.float32, copy=False)
    wt_use = np.power(pre["tgt_cnt"], beta).astype(np.float32)

    S = sp.csr_matrix(
        (w_src, (pre["src_rows"], pre["src_cols"])),
        shape=(pre["idx_count"], num_items),
        dtype=np.float32,
    )
    T = sp.csr_matrix(
        (wt_use, (pre["tgt_rows"], pre["tgt_cols"])),
        shape=(pre["idx_count"], num_items),
        dtype=np.float32,
    )
    G = (S.T @ S).toarray()
    G[np.arange(num_items), np.arange(num_items)] += np.float32(reg_weight)
    K_csc = (S.T @ T).tocsc()
    del S, T

    G_t = torch.from_numpy(G).to(device="cuda", dtype=torch.float32)
    del G
    torch.linalg.cholesky(G_t, out=G_t)
    X_g = _csr_to_torch_gpu(X_inf)
    n_u = tgt.shape[0]

    # Exact row stats for ACT-R sparse matrix
    A_csc = A_log_sp.tocsc()
    sum_a = np.asarray(A_log_sp.sum(axis=1)).ravel().astype(np.float64)
    sum_a2 = np.asarray(A_log_sp.power(2).sum(axis=1)).ravel().astype(np.float64)
    mu_a = (sum_a / num_items).astype(np.float32)
    var_a = np.maximum(sum_a2 / num_items - (sum_a / num_items) ** 2, 0.0)
    sd_a = np.maximum(np.sqrt(var_a), 1e-8).astype(np.float32)
    mu_a_g = torch.from_numpy(mu_a[:, None]).cuda()
    sd_a_g = torch.from_numpy(sd_a[:, None]).cuda()

    # Pass 1: exact per-user mean and std of TALE scores
    sum_t = torch.zeros((n_u, 1), device="cuda", dtype=torch.float64)
    sum_t2 = torch.zeros((n_u, 1), device="cuda", dtype=torch.float64)
    for c0 in range(0, num_items, col_chunk):
        c1 = min(num_items, c0 + col_chunk)
        K_c = torch.from_numpy(K_csc[:, c0:c1].toarray().astype(np.float32, copy=False)).to("cuda")
        W_c = torch.cholesky_solve(K_c, G_t, upper=False)
        del K_c
        sub = torch.sparse.mm(X_g, W_c).to(torch.float64)
        sum_t += sub.sum(dim=1, keepdim=True)
        sum_t2 += (sub * sub).sum(dim=1, keepdim=True)
        del W_c, sub

    mu_t_g = (sum_t / num_items).to(torch.float32)
    sd_t_g = torch.clamp(torch.sqrt(torch.clamp(sum_t2 / num_items - (sum_t / num_items) ** 2, min=0.0)), min=1e-8).to(torch.float32)

    # Pass 2: streaming topk(20) on blended z-scores
    best_val = torch.full((n_u, 20), -1e30, device="cuda", dtype=torch.float32)
    best_idx = torch.zeros((n_u, 20), device="cuda", dtype=torch.int64)
    w_a = float(weight_actr)
    w_t = 1.0 - w_a

    for c0 in range(0, num_items, col_chunk):
        c1 = min(num_items, c0 + col_chunk)
        k_top = min(20, c1 - c0)
        K_c = torch.from_numpy(K_csc[:, c0:c1].toarray().astype(np.float32, copy=False)).to("cuda")
        W_c = torch.cholesky_solve(K_c, G_t, upper=False)
        del K_c
        sub_t = torch.sparse.mm(X_g, W_c)
        del W_c
        z_t = (sub_t - mu_t_g) / sd_t_g
        del sub_t
        sub_a = torch.from_numpy(A_csc[:, c0:c1].toarray().astype(np.float32, copy=False)).to("cuda")
        z_a = (sub_a - mu_a_g) / sd_a_g
        del sub_a
        blend = w_t * z_t + w_a * z_a
        del z_t, z_a
        v_c, i_c = torch.topk(blend, k_top, dim=1)
        del blend
        i_c = i_c + c0
        cat_v = torch.cat([best_val, v_c], dim=1)
        cat_i = torch.cat([best_idx, i_c], dim=1)
        top_v, sel = torch.topk(cat_v, 20, dim=1)
        best_val = top_v
        best_idx = torch.gather(cat_i, 1, sel)
        del v_c, i_c, cat_v, cat_i, sel

    tk_np = best_idx.cpu().numpy()
    del G_t, K_csc, X_g, best_val, best_idx, mu_t_g, sd_t_g, mu_a_g, sd_a_g
    torch.cuda.empty_cache()
    gc.collect()
    r10, n10, r20, n20 = _metrics_from_topk20(tk_np, tgt[:, None])
    return (
        {
            "Recall@10": round(float(np.mean(r10)), 4),
            "NDCG@10": round(float(np.mean(n10)), 4),
            "Recall@20": round(float(np.mean(r20)), 4),
            "NDCG@20": round(float(np.mean(n20)), 4),
        },
        n10,
    )


def eval_personal_and_actr_vectors(sequences, num_items, d_actr=0.05, delta_days=1.0 / 86400.0):
    """Exact Personal-Freq and ACT-R BLA evaluation returning per-user NDCG@10 vectors."""
    n_users = len(sequences)
    pop_cnt = np.zeros(num_items, dtype=np.float64)
    for seq in sequences:
        for _, it in seq[:-1]:
            pop_cnt[it] += 1.0
    pop_top20 = np.argsort(-pop_cnt)[:20].tolist()

    def eval_ranking(get_ranked_fn):
        r10 = np.zeros(n_users, dtype=np.float64)
        n10 = np.zeros(n_users, dtype=np.float64)
        for u, seq in enumerate(sequences):
            tgt = seq[-1][1]
            tr = seq[:-1]
            top = get_ranked_fn(tr)
            if len(top) < 20:
                s_top = set(top)
                for p_it in pop_top20:
                    if p_it not in s_top:
                        top.append(p_it)
                        s_top.add(p_it)
                        if len(top) >= 20:
                            break
            top20 = top[:20]
            if tgt in top20:
                rk = top20.index(tgt)
                if rk < 10:
                    r10[u] = 100.0
                    n10[u] = (1.0 / math.log2(rk + 2.0)) * 100.0
        return {"NDCG@10": round(float(np.mean(n10)), 4), "Recall@10": round(float(np.mean(r10)), 4)}, n10

    def rank_freq(tr):
        cnt, last_t = {}, {}
        for ts, it in tr:
            cnt[it] = cnt.get(it, 0) + 1
            last_t[it] = ts
        return sorted(cnt.keys(), key=lambda it: (cnt[it], last_t[it], pop_cnt[it]), reverse=True)[:20]

    def rank_actr(tr):
        t_last = tr[-1][0] / 86400.0
        act = {}
        for ts, it in tr:
            dt = max(0.0, t_last - ts / 86400.0) + delta_days
            act[it] = act.get(it, 0.0) + (dt ** (-d_actr))
        return sorted(act.keys(), key=lambda it: (act[it], pop_cnt[it]), reverse=True)[:20]

    return eval_ranking(rank_freq), eval_ranking(rank_actr)


def run_v6_all():
    t0_all = time.time()
    ra_8k = json.load(open(os.path.join(P0_RES_DIR, "route_a_tale_8kernels_results.json"), encoding="utf-8"))
    v4_p1 = json.load(open(os.path.join(P0_RES_DIR, "v4_part1_fair_exp_results.json"), encoding="utf-8"))
    v4_p2 = json.load(open(os.path.join(P0_RES_DIR, "v4_part2_controls_results.json"), encoding="utf-8"))
    v5_res = json.load(open(os.path.join(P0_RES_DIR, "v5_fixes_results.json"), encoding="utf-8"))

    out_path = os.path.join(P0_RES_DIR, "v6_fixes_results.json")
    out = {
        "v6_1a_train_only_widened_tau_inf": {},
        "v6_1b_shuffled_ts_exp9_and_ml": {},
        "v6_2_global_split_cotuned_controls": {},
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
        if ds in out["v6_2_global_split_cotuned_controls"]:
            print(f"[Skip] {ds} already completed in {out_path}", flush=True)
            continue

        t_ds = time.time()
        print("\n" + "=" * 78)
        print(f"V6 SUITE: {ds}")
        print("=" * 78, flush=True)

        seqs, n_u, n_i = load_dataset(ds)
        val_seqs = build_val_sequences(seqs)
        base_cfg = ra_8k[ds]["base_tale_cfg"]
        reg = float(base_cfg["reg_weight"])
        beta = float(base_cfg["beta"])
        tau_inf_base = float(base_cfg["tau_inf"])
        win_days = float(base_cfg["window_days"])
        tau0 = float(base_cfg["tau0"])
        tau_3, exp_9 = get_tau_grids(ds, tau0, True)
        tau_3 = [float(x) for x in tau_3]
        exp_9 = [float(x) for x in exp_9]
        ml_alphas = [0.30, 0.55, 0.80]
        tau_5_fair = tau_3 + [10.0, 50.0]

        tc_val = compute_causal_trend_counts(val_seqs, window_days=win_days)
        tc_te = compute_causal_trend_counts(seqs, window_days=win_days)
        pre_val = preextract_tale_pairs_with_pos(val_seqs, 50, tc_val)
        pre_te = preextract_tale_pairs_with_pos(seqs, 50, tc_te)
        scb_val = np.power(pre_val["src_cnt"], beta).astype(np.float32)
        wt_val = np.power(pre_val["tgt_cnt"], beta).astype(np.float32)
        scb_te = np.power(pre_te["src_cnt"], beta).astype(np.float32)
        wt_te = np.power(pre_te["tgt_cnt"], beta).astype(np.float32)

        inf_val = preextract_inf_data(val_seqs, 50)
        inf_te = preextract_inf_data(seqs, 50)
        tgt_val, tgt_te = inf_val["test_target"], inf_te["test_target"]
        X_pos_val = {lbl: build_X_inf_pos_vec(inf_val, n_i, ti) for lbl, ti in zip(tau_inf_labels, tau_inf_grid)}
        X_pos_te = {lbl: build_X_inf_pos_vec(inf_te, n_i, ti) for lbl, ti in zip(tau_inf_labels, tau_inf_grid)}

        # ==================================================================
        # V6-1a: Train-Only ML vs 9-tau Pure_Exp under widened tau_inf grid
        # ==================================================================
        # (1) Pure_Exp 9-tau x 8 tau_inf validation sweep
        exp9_val_table = {}
        best_exp_v, best_exp_cfg = -1.0, None
        for t_tr in exp_9:
            w_v = eval_temporal_kernel(pre_val["src_dt"], t_tr, "Pure_Exp", None)
            vr = fit_and_eval_chunked_gpu(pre_val, n_i, reg, beta, w_v, X_pos_val, tgt_val, scb_val, wt_val)
            exp9_val_table[str(t_tr)] = {l: vr[l][0]["Unmasked_NDCG10"] for l in tau_inf_labels}
            for l in tau_inf_labels:
                if vr[l][0]["Unmasked_NDCG10"] > best_exp_v:
                    best_exp_v = vr[l][0]["Unmasked_NDCG10"]
                    best_exp_cfg = (t_tr, l)

        # Evaluate PureExp_10d_S (locked tau_tr=10d, best tau_inf on val) and Jointly Retuned PureExp
        tau_pe_locked = float(v4_p1["exp9_curves_and_constant"][ds]["pure_exp_9_summary"]["unmasked"]["best_cfg"]["tau_train"])
        best_pe_locked_lbl = max(tau_inf_labels, key=lambda l: exp9_val_table[str(tau_pe_locked)][l])
        w_pe_lck = eval_temporal_kernel(pre_te["src_dt"], tau_pe_locked, "Pure_Exp", None)
        te_pe_lck = fit_and_eval_chunked_gpu(pre_te, n_i, reg, beta, w_pe_lck, X_pos_te, tgt_te, scb_te, wt_te)

        if abs(best_exp_cfg[0] - tau_pe_locked) < 1e-9:
            te_pe_ret = te_pe_lck
        else:
            w_pe_ret = eval_temporal_kernel(pre_te["src_dt"], best_exp_cfg[0], "Pure_Exp", None)
            te_pe_ret = fit_and_eval_chunked_gpu(pre_te, n_i, reg, beta, w_pe_ret, X_pos_te, tgt_te, scb_te, wt_te)

        # (2) ML_Exact 5-tau (3 primary + [10, 50]) x 3 alpha x 8 tau_inf validation sweep
        ml_val_table = {}
        best_ml_prim_v, best_ml_prim_cfg = -1.0, None
        best_ml_fair_v, best_ml_fair_cfg = -1.0, None
        for t_tr in tau_5_fair:
            is_prim = t_tr in tau_3
            for al in ml_alphas:
                w_v = eval_temporal_kernel(pre_val["src_dt"], t_tr, "ML_Exact", al)
                vr = fit_and_eval_chunked_gpu(pre_val, n_i, reg, beta, w_v, X_pos_val, tgt_val, scb_val, wt_val)
                key = f"{t_tr:.5g}|{al:.2f}"
                ml_val_table[key] = {l: vr[l][0]["Unmasked_NDCG10"] for l in tau_inf_labels}
                for l in tau_inf_labels:
                    v_score = vr[l][0]["Unmasked_NDCG10"]
                    if is_prim and v_score > best_ml_prim_v:
                        best_ml_prim_v = v_score
                        best_ml_prim_cfg = (t_tr, al, l)
                    if v_score > best_ml_fair_v:
                        best_ml_fair_v = v_score
                        best_ml_fair_cfg = (t_tr, al, l)

        ml_tr_cfg = ra_8k[ds]["unmasked_results"]["ML_Exact"]["best_cfg"]
        ml_lck_key = f"{float(ml_tr_cfg['tau_train']):.5g}|{float(ml_tr_cfg['param']):.2f}"
        best_ml_lck_lbl = max(tau_inf_labels, key=lambda l: ml_val_table[ml_lck_key][l])

        w_ml_lck = eval_temporal_kernel(pre_te["src_dt"], ml_tr_cfg["tau_train"], "ML_Exact", ml_tr_cfg["param"])
        te_ml_lck = fit_and_eval_chunked_gpu(pre_te, n_i, reg, beta, w_ml_lck, X_pos_te, tgt_te, scb_te, wt_te)

        # Mandatory V5-1 numerical equivalence assert (< 0.005 pp)
        v5_ml_expected = float(v5_res["v5_1_slow_positional_control"][ds]["ML_TrainOnly_S"]["val_best_test"]["Unmasked_NDCG10"])
        v6_ml_got = te_ml_lck[best_ml_lck_lbl][0]["Unmasked_NDCG10"]
        assert abs(v6_ml_got - v5_ml_expected) < 0.005, f"{ds} ML_TrainOnly_S mismatch: {v6_ml_got} vs {v5_ml_expected}"

        if (abs(best_ml_prim_cfg[0] - float(ml_tr_cfg["tau_train"])) < 1e-9 and abs(best_ml_prim_cfg[1] - float(ml_tr_cfg["param"])) < 1e-9):
            te_ml_prim = te_ml_lck
        else:
            w_ml_p = eval_temporal_kernel(pre_te["src_dt"], best_ml_prim_cfg[0], "ML_Exact", best_ml_prim_cfg[1])
            te_ml_prim = fit_and_eval_chunked_gpu(pre_te, n_i, reg, beta, w_ml_p, X_pos_te, tgt_te, scb_te, wt_te)

        if (abs(best_ml_fair_cfg[0] - best_ml_prim_cfg[0]) < 1e-9 and abs(best_ml_fair_cfg[1] - best_ml_prim_cfg[1]) < 1e-9):
            te_ml_fair = te_ml_prim
        elif (abs(best_ml_fair_cfg[0] - float(ml_tr_cfg["tau_train"])) < 1e-9 and abs(best_ml_fair_cfg[1] - float(ml_tr_cfg["param"])) < 1e-9):
            te_ml_fair = te_ml_lck
        else:
            w_ml_f = eval_temporal_kernel(pre_te["src_dt"], best_ml_fair_cfg[0], "ML_Exact", best_ml_fair_cfg[1])
            te_ml_fair = fit_and_eval_chunked_gpu(pre_te, n_i, reg, beta, w_ml_f, X_pos_te, tgt_te, scb_te, wt_te)

        # Paired tests for the 3 comparisons
        cmp_locked = paired_stat_test(te_ml_lck[best_ml_lck_lbl][1], te_pe_lck[best_pe_locked_lbl][1])
        cmp_retuned_prim = paired_stat_test(te_ml_prim[best_ml_prim_cfg[2]][1], te_pe_ret[best_exp_cfg[1]][1])
        cmp_retuned_fair = paired_stat_test(te_ml_fair[best_ml_fair_cfg[2]][1], te_pe_ret[best_exp_cfg[1]][1])
        p_holm_1a = holm_correction({
            "locked": cmp_locked["p_wilcoxon"],
            "retuned_prim": cmp_retuned_prim["p_wilcoxon"],
            "retuned_fair": cmp_retuned_fair["p_wilcoxon"],
        })
        cmp_locked["p_holm"] = p_holm_1a["locked"]
        cmp_retuned_prim["p_holm"] = p_holm_1a["retuned_prim"]
        cmp_retuned_fair["p_holm"] = p_holm_1a["retuned_fair"]

        # Also store default tau_inf (5 / 2) reference from exact same test fits
        base_lbl = str(int(tau_inf_base))
        cmp_default_check = paired_stat_test(te_ml_lck[base_lbl][1], te_pe_lck[base_lbl][1])

        out["v6_1a_train_only_widened_tau_inf"][ds] = {
            "tau_inf_base": tau_inf_base,
            "default_tau_inf_check": {
                "ML_Exact": te_ml_lck[base_lbl][0],
                "Pure_Exp_9tau": te_pe_lck[base_lbl][0],
                "ML_minus_Exp9": cmp_default_check,
            },
            "locked_S_widened_tau_inf": {
                "ML_cfg": {"tau_train": float(ml_tr_cfg["tau_train"]), "alpha": float(ml_tr_cfg["param"]), "tau_inf": best_ml_lck_lbl},
                "PureExp_cfg": {"tau_train": tau_pe_locked, "tau_inf": best_pe_locked_lbl},
                "ML_test": te_ml_lck[best_ml_lck_lbl][0],
                "PureExp_test": te_pe_lck[best_pe_locked_lbl][0],
                "ML_minus_Exp9": cmp_locked,
            },
            "retuned_primary_grid": {
                "ML_cfg": {"tau_train": best_ml_prim_cfg[0], "alpha": best_ml_prim_cfg[1], "tau_inf": best_ml_prim_cfg[2], "val_NDCG10": best_ml_prim_v},
                "PureExp_cfg": {"tau_train": best_exp_cfg[0], "tau_inf": best_exp_cfg[1], "val_NDCG10": best_exp_v},
                "ML_test": te_ml_prim[best_ml_prim_cfg[2]][0],
                "PureExp_test": te_pe_ret[best_exp_cfg[1]][0],
                "ML_minus_Exp9": cmp_retuned_prim,
            },
            "retuned_fair_horizon_grid": {
                "ML_cfg": {"tau_train": best_ml_fair_cfg[0], "alpha": best_ml_fair_cfg[1], "tau_inf": best_ml_fair_cfg[2], "val_NDCG10": best_ml_fair_v},
                "PureExp_cfg": {"tau_train": best_exp_cfg[0], "tau_inf": best_exp_cfg[1], "val_NDCG10": best_exp_v},
                "ML_test": te_ml_fair[best_ml_fair_cfg[2]][0],
                "PureExp_test": te_pe_ret[best_exp_cfg[1]][0],
                "ML_minus_Exp9": cmp_retuned_fair,
            },
            "exp9_val_table": exp9_val_table,
        }
        print(
            f"  [V6-1a {ds}] Default(t_inf={base_lbl}): ML={te_ml_lck[base_lbl][0]['Unmasked_NDCG10']:.2f} vs Exp9={te_pe_lck[base_lbl][0]['Unmasked_NDCG10']:.2f} ({cmp_default_check['abs_diff']:+.3f})\n"
            f"    Locked_S : ML(t_inf={best_ml_lck_lbl})={te_ml_lck[best_ml_lck_lbl][0]['Unmasked_NDCG10']:.3f} vs Exp9(t_inf={best_pe_locked_lbl})={te_pe_lck[best_pe_locked_lbl][0]['Unmasked_NDCG10']:.3f} | diff={cmp_locked['abs_diff']:+.3f} (p={cmp_locked['p_wilcoxon']:.2e}, pH={cmp_locked['p_holm']:.2e})\n"
            f"    RetunePri: ML(tau={best_ml_prim_cfg[0]:.3g},a={best_ml_prim_cfg[1]},ti={best_ml_prim_cfg[2]})={te_ml_prim[best_ml_prim_cfg[2]][0]['Unmasked_NDCG10']:.3f} vs Exp9(tau={best_exp_cfg[0]:.3g},ti={best_exp_cfg[1]})={te_pe_ret[best_exp_cfg[1]][0]['Unmasked_NDCG10']:.3f} | diff={cmp_retuned_prim['abs_diff']:+.3f} (p={cmp_retuned_prim['p_wilcoxon']:.2e}, pH={cmp_retuned_prim['p_holm']:.2e})\n"
            f"    RetuneHr : ML(tau={best_ml_fair_cfg[0]:.3g},a={best_ml_fair_cfg[1]},ti={best_ml_fair_cfg[2]})={te_ml_fair[best_ml_fair_cfg[2]][0]['Unmasked_NDCG10']:.3f} vs Exp9={te_pe_ret[best_exp_cfg[1]][0]['Unmasked_NDCG10']:.3f} | diff={cmp_retuned_fair['abs_diff']:+.3f} (p={cmp_retuned_fair['p_wilcoxon']:.2e}, pH={cmp_retuned_fair['p_holm']:.2e})",
            flush=True,
        )

        # ==================================================================
        # V6-1b: Shuffled_TS on 9-tau Pure_Exp & ML_Exact (Train-Only)
        # ==================================================================
        shuf_seqs = shuffle_user_gaps(seqs, seed=42)
        tc_sh = compute_causal_trend_counts(shuf_seqs, window_days=win_days)
        pre_sh = preextract_tale_pairs_with_pos(shuf_seqs, 50, tc_sh)
        inf_sh = preextract_inf_data(shuf_seqs, 50)
        tgt_sh = inf_sh["test_target"]
        scb_sh = np.power(pre_sh["src_cnt"], beta).astype(np.float32)
        wt_sh = np.power(pre_sh["tgt_cnt"], beta).astype(np.float32)
        X_pos_sh = {
            lbl: build_X_inf_pos_vec(inf_sh, n_i, None if lbl == "inf" else float(lbl))
            for lbl in sorted({base_lbl, best_ml_lck_lbl, best_pe_locked_lbl, best_exp_cfg[1]})
        }

        w_pe_sh = eval_temporal_kernel(pre_sh["src_dt"], tau_pe_locked, "Pure_Exp", None)
        te_pe_sh = fit_and_eval_chunked_gpu(pre_sh, n_i, reg, beta, w_pe_sh, X_pos_sh, tgt_sh, scb_sh, wt_sh)
        w_ml_sh = eval_temporal_kernel(pre_sh["src_dt"], ml_tr_cfg["tau_train"], "ML_Exact", ml_tr_cfg["param"])
        te_ml_sh = fit_and_eval_chunked_gpu(pre_sh, n_i, reg, beta, w_ml_sh, X_pos_sh, tgt_sh, scb_sh, wt_sh)

        # Compare at default tau_inf (5/2) and at widened Locked_S tau_inf*
        shuf_def_pe = paired_stat_test(te_pe_sh[base_lbl][1], te_pe_lck[base_lbl][1])
        shuf_def_ml = paired_stat_test(te_ml_sh[base_lbl][1], te_ml_lck[base_lbl][1])
        shuf_def_gap = paired_stat_test(te_ml_sh[base_lbl][1], te_pe_sh[base_lbl][1])

        shuf_wid_pe = paired_stat_test(te_pe_sh[best_pe_locked_lbl][1], te_pe_lck[best_pe_locked_lbl][1])
        shuf_wid_ml = paired_stat_test(te_ml_sh[best_ml_lck_lbl][1], te_ml_lck[best_ml_lck_lbl][1])
        shuf_wid_gap = paired_stat_test(te_ml_sh[best_ml_lck_lbl][1], te_pe_sh[best_pe_locked_lbl][1])

        out["v6_1b_shuffled_ts_exp9_and_ml"][ds] = {
            "default_tau_inf": {
                "tau_inf": base_lbl,
                "PureExp_Orig": te_pe_lck[base_lbl][0],
                "PureExp_Shuf": te_pe_sh[base_lbl][0],
                "PureExp_Shuf_minus_Orig": shuf_def_pe,
                "ML_Orig": te_ml_lck[base_lbl][0],
                "ML_Shuf": te_ml_sh[base_lbl][0],
                "ML_Shuf_minus_Orig": shuf_def_ml,
                "ML_Shuf_minus_PureExp_Shuf": shuf_def_gap,
            },
            "widened_locked_tau_inf": {
                "tau_inf_ML": best_ml_lck_lbl,
                "tau_inf_Exp9": best_pe_locked_lbl,
                "PureExp_Orig": te_pe_lck[best_pe_locked_lbl][0],
                "PureExp_Shuf": te_pe_sh[best_pe_locked_lbl][0],
                "PureExp_Shuf_minus_Orig": shuf_wid_pe,
                "ML_Orig": te_ml_lck[best_ml_lck_lbl][0],
                "ML_Shuf": te_ml_sh[best_ml_lck_lbl][0],
                "ML_Shuf_minus_Orig": shuf_wid_ml,
                "ML_Shuf_minus_PureExp_Shuf": shuf_wid_gap,
            },
        }
        print(
            f"  [V6-1b Shuf {ds}] Default(ti={base_lbl}): Exp9 {te_pe_lck[base_lbl][0]['Unmasked_NDCG10']:.2f}->{te_pe_sh[base_lbl][0]['Unmasked_NDCG10']:.2f} ({shuf_def_pe['abs_diff']:+.3f}, p={shuf_def_pe['p_wilcoxon']:.2e}) | "
            f"ML(Shuf)-Exp9(Shuf)={shuf_def_gap['abs_diff']:+.3f} (p={shuf_def_gap['p_wilcoxon']:.2e})\n"
            f"    Widened(ti={best_ml_lck_lbl}/{best_pe_locked_lbl}): Exp9 {te_pe_lck[best_pe_locked_lbl][0]['Unmasked_NDCG10']:.2f}->{te_pe_sh[best_pe_locked_lbl][0]['Unmasked_NDCG10']:.2f} ({shuf_wid_pe['abs_diff']:+.3f}) | "
            f"ML {te_ml_lck[best_ml_lck_lbl][0]['Unmasked_NDCG10']:.2f}->{te_ml_sh[best_ml_lck_lbl][0]['Unmasked_NDCG10']:.2f} ({shuf_wid_ml['abs_diff']:+.3f}) | ML(Shuf)-Exp9(Shuf)={shuf_wid_gap['abs_diff']:+.3f} (p={shuf_wid_gap['p_wilcoxon']:.2e})",
            flush=True,
        )
        del shuf_seqs, pre_sh, inf_sh, X_pos_sh

        # ==================================================================
        # V6-2: 90% Global Temporal Split Co-Tuned Pure_Exp & Hybrid Stats
        # ==================================================================
        gt_seqs, t_cut = build_global_temporal_split(seqs, train_frac=0.90)
        tc_gt = compute_causal_trend_counts(gt_seqs, window_days=win_days)
        pre_gt = preextract_tale_pairs_with_pos(gt_seqs, 50, tc_gt)
        inf_gt = preextract_inf_data(gt_seqs, 50)
        tgt_gt = inf_gt["test_target"]
        scb_gt = np.power(pre_gt["src_cnt"], beta).astype(np.float32)
        wt_gt = np.power(pre_gt["tgt_cnt"], beta).astype(np.float32)

        fb_cfgs = v4_p1["table9_mobility_both_fair_tautr"][ds]
        both_ml_cfg = v4_p1["table9_p01_9tau"][ds]["unmasked"]["summary"]["Both"]["ML_Exact"]["cfg"]
        pe_locked_both_tq = float(v5_res["v5_2_pure_exp_locked_both"][ds]["tau_q"])

        gt_jobs = [
            ("Pure_Exp_Both", "Pure_Exp", tau_pe_locked, None, pe_locked_both_tq),
            ("Pure_Exp_FairBoth", "Pure_Exp", fb_cfgs["Pure_Exp"]["cfg"]["tau_train"], None, fb_cfgs["Pure_Exp"]["cfg"]["tau_q"]),
            ("ML_Exact_Both", "ML_Exact", both_ml_cfg["tau_train"], both_ml_cfg["param"], both_ml_cfg["tau_q"]),
            ("ML_Exact_FairBoth", "ML_Exact", fb_cfgs["ML_Exact"]["cfg"]["tau_train"], fb_cfgs["ML_Exact"]["cfg"]["param"], fb_cfgs["ML_Exact"]["cfg"]["tau_q"]),
            ("Log_Decay_FairBoth", "Log_Decay", fb_cfgs["Log_Decay"]["cfg"]["tau_train"], fb_cfgs["Log_Decay"]["cfg"]["param"], fb_cfgs["Log_Decay"]["cfg"]["tau_q"]),
            ("TALE_Clipped_FairBoth", "TALE_Clipped", fb_cfgs["TALE_Clipped"]["cfg"]["tau_train"], fb_cfgs["TALE_Clipped"]["cfg"]["param"], fb_cfgs["TALE_Clipped"]["cfg"]["tau_q"]),
        ]
        gt_res = {}
        gt_vecs = {}
        for label, kn, tt, kp, tq in gt_jobs:
            w_tr_gt = eval_temporal_kernel(pre_gt["src_dt"], tt, kn, kp)
            X_gt, _, _ = build_X_inf_fast(inf_gt, n_i, "realtime", tq, kn, kp)
            r_gt = fit_and_eval_chunked_gpu(pre_gt, n_i, reg, beta, w_tr_gt, {label: X_gt}, tgt_gt, scb_gt, wt_gt)
            gt_res[label] = r_gt[label][0]
            gt_vecs[label] = r_gt[label][1]

        # Mandatory V4 Global Split equivalence assertions (< 0.005 pp)
        v4_gt = v4_p2["stage2f_global_temporal_split"][ds]["models"]
        assert abs(gt_res["ML_Exact_Both"]["Unmasked_NDCG10"] - v4_gt["ML_Exact_Both"]["NDCG@10"]) < 0.005
        assert abs(gt_res["ML_Exact_FairBoth"]["Unmasked_NDCG10"] - v4_gt["ML_Exact_FairBoth"]["NDCG@10"]) < 0.005

        # Personal-Freq, ACT-R, and TALE_Both+ACT-R per-user vectors on Global Split
        d_star = float(v4_p2["stage2a_actr_d_and_hybrids"][ds]["best_d"])
        w_hyb = float(v4_p2["stage2a_actr_d_and_hybrids"][ds]["hybrid_results"]["d_star"]["hybrids"]["TALE_ML_Both+ACTR"]["best_w_actr"])
        (pf_res, pf_vec), (ac_res, ac_vec) = eval_personal_and_actr_vectors(gt_seqs, n_i, d_actr=d_star)
        assert abs(pf_res["NDCG@10"] - v4_gt["Personal-Freq"]["NDCG@10"]) < 0.005
        assert abs(ac_res["NDCG@10"] - v4_gt["ACT-R_BLA"]["NDCG@10"]) < 0.005

        A_gt = build_actr_log1p_sparse(gt_seqs, n_i, d_actr=d_star)
        w_ml_b = eval_temporal_kernel(pre_gt["src_dt"], both_ml_cfg["tau_train"], "ML_Exact", both_ml_cfg["param"])
        X_ml_b, _, _ = build_X_inf_fast(inf_gt, n_i, "realtime", both_ml_cfg["tau_q"], "ML_Exact", both_ml_cfg["param"])
        hyb_res, hyb_vec = eval_hybrid_chunked_gpu(pre_gt, n_i, reg, beta, w_ml_b, X_ml_b, A_gt, tgt_gt, w_hyb)
        assert abs(hyb_res["NDCG@10"] - v4_gt["TALE_Both+ACTR"]["NDCG@10"]) < 0.005, (
            f"{ds} TALE_Both+ACTR mismatch: {hyb_res['NDCG@10']} vs {v4_gt['TALE_Both+ACTR']['NDCG@10']}"
        )

        # Same-regime paired comparisons on Global Split
        cmp_gt = {
            "ML_Both_vs_Exp9_Both": paired_stat_test(gt_vecs["ML_Exact_Both"], gt_vecs["Pure_Exp_Both"]),
            "ML_FairBoth_vs_Exp9_FairBoth": paired_stat_test(gt_vecs["ML_Exact_FairBoth"], gt_vecs["Pure_Exp_FairBoth"]),
            "Log_FairBoth_vs_Exp9_FairBoth": paired_stat_test(gt_vecs["Log_Decay_FairBoth"], gt_vecs["Pure_Exp_FairBoth"]),
            "Clip_FairBoth_vs_Exp9_FairBoth": paired_stat_test(gt_vecs["TALE_Clipped_FairBoth"], gt_vecs["Pure_Exp_FairBoth"]),
            "Hyb_vs_PersonalFreq": paired_stat_test(hyb_vec, pf_vec),
            "Hyb_vs_ACTR": paired_stat_test(hyb_vec, ac_vec),
        }
        ph_fb = holm_correction({
            "ML_FairBoth": cmp_gt["ML_FairBoth_vs_Exp9_FairBoth"]["p_wilcoxon"],
            "Log_FairBoth": cmp_gt["Log_FairBoth_vs_Exp9_FairBoth"]["p_wilcoxon"],
            "Clip_FairBoth": cmp_gt["Clip_FairBoth_vs_Exp9_FairBoth"]["p_wilcoxon"],
        })
        cmp_gt["ML_FairBoth_vs_Exp9_FairBoth"]["p_holm"] = ph_fb["ML_FairBoth"]
        cmp_gt["Log_FairBoth_vs_Exp9_FairBoth"]["p_holm"] = ph_fb["Log_FairBoth"]
        cmp_gt["Clip_FairBoth_vs_Exp9_FairBoth"]["p_holm"] = ph_fb["Clip_FairBoth"]

        out["v6_2_global_split_cotuned_controls"][ds] = {
            "n_test_users": len(gt_seqs),
            "SLIST_NDCG10": v4_gt["SLIST"]["NDCG@10"],
            "models": gt_res,
            "Personal_Freq": pf_res,
            "ACT_R": ac_res,
            "TALE_Both_ACTR": {**hyb_res, "d": d_star, "w": w_hyb},
            "comparisons": cmp_gt,
        }
        print(
            f"  [V6-2 Global {ds} n={len(gt_seqs)}] Exp9_Both={gt_res['Pure_Exp_Both']['Unmasked_NDCG10']:.3f} Exp9_FB={gt_res['Pure_Exp_FairBoth']['Unmasked_NDCG10']:.3f} | "
            f"ML_FB={gt_res['ML_Exact_FairBoth']['Unmasked_NDCG10']:.3f} ({cmp_gt['ML_FairBoth_vs_Exp9_FairBoth']['abs_diff']:+.3f}, pH={ph_fb['ML_FairBoth']:.2e}) | "
            f"Log_FB={gt_res['Log_Decay_FairBoth']['Unmasked_NDCG10']:.3f} ({cmp_gt['Log_FairBoth_vs_Exp9_FairBoth']['abs_diff']:+.3f}, pH={ph_fb['Log_FairBoth']:.2e}) | "
            f"Clip_FB={gt_res['TALE_Clipped_FairBoth']['Unmasked_NDCG10']:.3f} ({cmp_gt['Clip_FairBoth_vs_Exp9_FairBoth']['abs_diff']:+.3f}, pH={ph_fb['Clip_FairBoth']:.2e})\n"
            f"    Hyb={hyb_res['NDCG@10']:.3f} vs Freq={pf_res['NDCG@10']:.3f} ({cmp_gt['Hyb_vs_PersonalFreq']['abs_diff']:+.3f}, p={cmp_gt['Hyb_vs_PersonalFreq']['p_wilcoxon']:.2e}) | "
            f"vs ACTR={ac_res['NDCG@10']:.3f} ({cmp_gt['Hyb_vs_ACTR']['abs_diff']:+.3f}, p={cmp_gt['Hyb_vs_ACTR']['p_wilcoxon']:.2e})",
            flush=True,
        )

        out["elapsed_sec"] = round(time.time() - t0_all, 2)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"  [Checkpoint] Saved {ds} to {out_path} ({time.time() - t_ds:.1f}s)", flush=True)

    print(f"\nALL V6 EXPERIMENTS FINISHED in {time.time() - t0_all:.1f}s -> {out_path}")


if __name__ == "__main__":
    run_v6_all()
