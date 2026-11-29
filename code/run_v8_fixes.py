"""
V8 GPU Supplement Reproducibility Script:
  - V8-1: Full Constant_S test curve across tau_pos,inf in {1, 2, 5, 10, 20, 50, 100, inf}
          and paired Wilcoxon p-values comparing Constant_S (tau*=inf) against ALL four
          co-tuned FairBoth kernels (Pure_Exp, TALE_Clipped, ML_Exact, Log_Decay) on
          Foursquare-TKY & Gowalla (resolving Must-Fix 2 + supplying Fig 3(b) test curves).
  - V8-2: Widened-tau_inf (ML_TrainOnly_S vs PureExp_10d_S) 6-category Foursquare-TKY audit
          plus widened-tau_inf and co-tuned FairBoth beyond-accuracy audits (Cov, LT, ARP,
          Nov, Gini + 3-metric Holm p-values) on Foursquare-TKY & Gowalla (Must-Fix 3 Scheme 2).
  - V8-3: MovieLens-1M widened positional inference upper-bound check across
          tau_inf in {1.5, 3, 6, 12, 24, 50, inf} for Constant, Pure_Exp, and ML_Exact
          (Optional 1 verification).

Saves verified outputs to results/v8_fixes_results.json.
"""
import gc
import json
import os
import time
import numpy as np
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
from run_e1_closed_form import compute_causal_trend_counts
from run_v3_part1_experiments import (
    build_X_inf_fast,
    load_fsq_item_categories,
    map_fsq_macro_category,
    preextract_inf_data,
    preextract_tale_pairs_with_pos,
)
from run_v3_part3_beyond_accuracy import compute_beyond_accuracy
from run_v6_fixes import build_X_inf_pos_vec, fit_and_eval_chunked_gpu
from v4_helpers import eval_with_gram_fast, fit_tale_gram_safe, prebuild_seen_batches


def get_unmasked_top10_and_ndcg_gpu(
    pre,
    num_items,
    reg_weight,
    beta,
    w_src_raw,
    X_inf,
    test_target,
    scb=None,
    w_tgt=None,
    col_chunk=2048,
    gpu_direct_thresh=10000,
):
    """Stream exact Unmasked top-10 item IDs & per-user NDCG@10 on GPU within < 2 GB VRAM."""
    if abs(beta) > 1e-12:
        scb_use = np.power(pre["src_cnt"], beta).astype(np.float32) if scb is None else scb
        w_src = (w_src_raw * scb_use).astype(np.float32, copy=False)
        wt_use = np.power(pre["tgt_cnt"], beta).astype(np.float32) if w_tgt is None else w_tgt
    else:
        w_src = w_src_raw.astype(np.float32, copy=False)
        wt_use = np.ones_like(pre["tgt_cnt"], dtype=np.float32)

    import scipy.sparse as sp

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

    n_u = test_target.shape[0]
    G_t = torch.from_numpy(G).to(device="cuda", dtype=torch.float32)
    del G
    torch.linalg.cholesky(G_t, out=G_t)

    if num_items <= gpu_direct_thresh:
        K_g = torch.from_numpy(K_csc.toarray().astype(np.float32, copy=False)).to("cuda")
        del K_csc
        W_g = torch.cholesky_solve(K_g, G_t, upper=False)
        del K_g, G_t
        top10 = np.zeros((n_u, 10), dtype=np.int32)
        b_u = 3000
        for u0 in range(0, n_u, b_u):
            u1 = min(n_u, u0 + b_u)
            Xb_g = _csr_to_torch_gpu(X_inf[u0:u1])
            sub_g = torch.sparse.mm(Xb_g, W_g)
            _, tk = torch.topk(sub_g, 10, dim=1)
            top10[u0:u1] = tk.cpu().numpy().astype(np.int32)
            del Xb_g, sub_g, tk
        del W_g
    else:
        X_g = _csr_to_torch_gpu(X_inf)
        best_val = torch.full((n_u, 10), -1e30, device="cuda", dtype=torch.float32)
        best_idx = torch.zeros((n_u, 10), device="cuda", dtype=torch.int64)
        for c0 in range(0, num_items, col_chunk):
            c1 = min(num_items, c0 + col_chunk)
            k_top = min(10, c1 - c0)
            K_c = torch.from_numpy(K_csc[:, c0:c1].toarray().astype(np.float32, copy=False)).to("cuda")
            W_c = torch.cholesky_solve(K_c, G_t, upper=False)
            del K_c
            sub = torch.sparse.mm(X_g, W_c)
            v_c, i_c = torch.topk(sub, k_top, dim=1)
            del sub, W_c
            merged_v = torch.cat([best_val, v_c], dim=1)
            merged_i = torch.cat([best_idx, i_c + c0], dim=1)
            new_v, pos = torch.topk(merged_v, 10, dim=1)
            best_val = new_v
            best_idx = torch.gather(merged_i, 1, pos)
            del v_c, i_c, merged_v, merged_i, pos
        del K_csc, G_t, X_g
        top10 = best_idx.cpu().numpy().astype(np.int32)
        del best_val, best_idx

    torch.cuda.empty_cache()
    gc.collect()
    h10 = top10 == test_target[:, None]
    ndcg10_u = np.where(h10.any(axis=1), 100.0 / np.log2(np.argmax(h10, axis=1) + 2.0), 0.0)
    return top10, ndcg10_u


def eval_mobility_top10_ba(
    pre,
    seqs,
    n_i,
    reg,
    beta,
    scb,
    wt,
    pop_cnt,
    n_tr_total,
    tau_train,
    kname,
    kparam,
    X_inf,
    tgt_te,
    expected_ndcg10,
    tag,
):
    w_src = (
        np.ones_like(pre["src_dt"], dtype=np.float32)
        if kname == "Constant"
        else eval_temporal_kernel(pre["src_dt"], tau_train, kname, kparam)
    )
    top10, ndcg10_u = get_unmasked_top10_and_ndcg_gpu(
        pre, n_i, reg, beta, w_src, X_inf, tgt_te, scb=scb, w_tgt=wt, col_chunk=2048
    )
    mean_n10 = float(np.mean(ndcg10_u))
    assert abs(mean_n10 - expected_ndcg10) < 0.01, (
        f"{tag} NDCG@10 mismatch: got {mean_n10:.4f} vs expected {expected_ndcg10:.4f}"
    )
    ba, uvs = compute_beyond_accuracy(top10, pop_cnt, n_tr_total, n_i)
    ba["NDCG@10_check"] = round(mean_n10, 4)
    return ndcg10_u, ba, uvs


def holm_ba_block(uvs_a, uvs_b):
    stats = {}
    p_raw = {}
    for met in ("LT@10", "ARP@10", "Nov@10"):
        st = paired_stat_test(uvs_a[met], uvs_b[met], n_boot=2000)
        stats[met] = st
        p_raw[met] = st["p_wilcoxon"]
    ph = holm_correction(p_raw)
    for met in stats:
        stats[met]["p_holm"] = ph[met]
    return stats


def run_v8_all():
    t0_all = time.time()
    ra_8k = json.load(open(os.path.join(P0_RES_DIR, "route_a_tale_8kernels_results.json"), encoding="utf-8"))
    v4_p1 = json.load(open(os.path.join(P0_RES_DIR, "v4_part1_fair_exp_results.json"), encoding="utf-8"))
    v6_res = json.load(open(os.path.join(P0_RES_DIR, "v6_fixes_results.json"), encoding="utf-8"))
    v7_res = json.load(open(os.path.join(P0_RES_DIR, "v7_fixes_results.json"), encoding="utf-8"))

    out_path = os.path.join(P0_RES_DIR, "v8_fixes_results.json")
    out = {
        "v8_1_constant_s_full": {},
        "v8_2_widened_categories": {},
        "v8_2_beyond_accuracy": {},
        "v8_3_ml1m_widened_tau_inf": {},
        "elapsed_sec": 0.0,
    }

    tau_inf_grid = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, None]
    tau_inf_labels = ["1", "2", "5", "10", "20", "50", "100", "inf"]

    # ======================================================================
    # V8-1 & V8-2: Mobility (Foursquare-TKY, Gowalla)
    # ======================================================================
    idx2rawcat = load_fsq_item_categories()

    for ds in ("Foursquare-TKY", "Gowalla"):
        t_ds = time.time()
        print("\n" + "=" * 78)
        print(f"V8 MOBILITY SUITE: {ds}")
        print("=" * 78, flush=True)

        seqs, n_u, n_i = load_dataset(ds)
        base_cfg = ra_8k[ds]["base_tale_cfg"]
        reg = float(base_cfg["reg_weight"])
        beta = float(base_cfg["beta"])
        win_days = float(base_cfg["window_days"])
        tau_inf_base = float(base_cfg["tau_inf"])
        base_lbl = str(int(tau_inf_base))

        tc_te = compute_causal_trend_counts(seqs, window_days=win_days)
        pre_te = preextract_tale_pairs_with_pos(seqs, 50, tc_te)
        scb_te = np.power(pre_te["src_cnt"], beta).astype(np.float32)
        wt_te = np.power(pre_te["tgt_cnt"], beta).astype(np.float32)

        inf_te = preextract_inf_data(seqs, 50)
        tgt_te = inf_te["test_target"]
        X_pos_te = {l: build_X_inf_pos_vec(inf_te, n_i, ti) for l, ti in zip(tau_inf_labels, tau_inf_grid)}

        # Pop counts for beyond-accuracy (strictly seq[:-1])
        pop_cnt = np.zeros(n_i, dtype=np.float64)
        n_tr_total = 0
        for seq in seqs:
            for _, it in seq[:-1]:
                pop_cnt[it] += 1.0
                n_tr_total += 1

        # ------------------------------------------------------------------
        # V8-1: Constant_S full test curve + pairwise vs ALL 4 FairBoth kernels
        # ------------------------------------------------------------------
        w_const_te = np.ones_like(pre_te["src_dt"], dtype=np.float32)
        te_c = fit_and_eval_chunked_gpu(
            pre_te, n_i, reg, beta, w_const_te, X_pos_te, tgt_te, scb_te, wt_te, col_chunk=2048
        )
        const_test_curve = {l: te_c[l][0] for l in tau_inf_labels}
        uv_const_inf = te_c["inf"][1]
        assert abs(const_test_curve[base_lbl]["Unmasked_NDCG10"] - float(v7_res["v7_1_constant_s"][ds]["default_tau_inf_test"]["Unmasked_NDCG10"])) < 0.005
        assert abs(const_test_curve["inf"]["Unmasked_NDCG10"] - float(v7_res["v7_1_constant_s"][ds]["val_best_test"]["Unmasked_NDCG10"])) < 0.005

        fb_cfgs = v4_p1["table9_mobility_both_fair_tautr"][ds]
        vs_fairboth = {}
        raw_p_fb = {}
        uv_fb_store = {}
        for kname in ("Pure_Exp", "TALE_Clipped", "ML_Exact", "Log_Decay"):
            cfg = fb_cfgs[kname]["cfg"]
            exp_n10 = float(fb_cfgs[kname]["NDCG@10"])
            w_fb = eval_temporal_kernel(pre_te["src_dt"], cfg["tau_train"], kname, cfg["param"])
            X_rt = build_X_inf_fast(inf_te, n_i, "realtime", cfg["tau_q"], kname, cfg["param"])[0]
            te_fb = fit_and_eval_chunked_gpu(
                pre_te, n_i, reg, beta, w_fb, {"rt": X_rt}, tgt_te, scb_te, wt_te, col_chunk=2048
            )
            got_n10 = float(te_fb["rt"][0]["Unmasked_NDCG10"])
            assert abs(got_n10 - exp_n10) < 0.005, f"{ds} {kname} FairBoth mismatch: {got_n10} vs {exp_n10}"
            st = paired_stat_test(uv_const_inf, te_fb["rt"][1], n_boot=2000)
            vs_fairboth[kname] = st
            raw_p_fb[kname] = st["p_wilcoxon"]
            if kname in ("Pure_Exp", "ML_Exact"):
                uv_fb_store[kname] = {"cfg": cfg, "X_rt": X_rt, "exp_n10": exp_n10}

        ph_fb = holm_correction(raw_p_fb)
        for kname in vs_fairboth:
            vs_fairboth[kname]["p_holm_4"] = ph_fb[kname]

        out["v8_1_constant_s_full"][ds] = {
            "test_curve": const_test_curve,
            "val_curve": v7_res["v7_1_constant_s"][ds]["val_curve"],
            "Constant_S_minus_FairBoth": vs_fairboth,
        }
        print(f"  [V8-1 Constant_S vs FairBoth] {ds}:")
        for kname, st in vs_fairboth.items():
            print(f"    vs {kname:12s}: diff={st['abs_diff']:+.4f} pp (p_wilc={st['p_wilcoxon']:.4g}, pH4={st['p_holm_4']:.4g})")

        # ------------------------------------------------------------------
        # V8-2: Widened Train-Only S (ML vs Exp9) & FairBoth Top-10 Beyond-Accuracy (+ FSQ Categories)
        # ------------------------------------------------------------------
        lck = v6_res["v6_1a_train_only_widened_tau_inf"][ds]["locked_S_widened_tau_inf"]
        ml_lck_cfg = lck["ML_cfg"]
        pe_lck_cfg = lck["PureExp_cfg"]
        ml_lck_n10 = float(lck["ML_test"]["Unmasked_NDCG10"])
        pe_lck_n10 = float(lck["PureExp_test"]["Unmasked_NDCG10"])

        uv_ml_s, ba_ml_s, uvs_ml_s = eval_mobility_top10_ba(
            pre_te, seqs, n_i, reg, beta, scb_te, wt_te, pop_cnt, n_tr_total,
            ml_lck_cfg["tau_train"], "ML_Exact", ml_lck_cfg["alpha"],
            X_pos_te[ml_lck_cfg["tau_inf"]], tgt_te, ml_lck_n10, f"{ds} ML_TrainOnly_S"
        )
        uv_pe_s, ba_pe_s, uvs_pe_s = eval_mobility_top10_ba(
            pre_te, seqs, n_i, reg, beta, scb_te, wt_te, pop_cnt, n_tr_total,
            pe_lck_cfg["tau_train"], "Pure_Exp", None,
            X_pos_te[pe_lck_cfg["tau_inf"]], tgt_te, pe_lck_n10, f"{ds} PureExp_10d_S"
        )
        _, ba_ml_fb, uvs_ml_fb = eval_mobility_top10_ba(
            pre_te, seqs, n_i, reg, beta, scb_te, wt_te, pop_cnt, n_tr_total,
            uv_fb_store["ML_Exact"]["cfg"]["tau_train"], "ML_Exact", uv_fb_store["ML_Exact"]["cfg"]["param"],
            uv_fb_store["ML_Exact"]["X_rt"], tgt_te, uv_fb_store["ML_Exact"]["exp_n10"], f"{ds} ML_FairBoth"
        )
        _, ba_pe_fb, uvs_pe_fb = eval_mobility_top10_ba(
            pre_te, seqs, n_i, reg, beta, scb_te, wt_te, pop_cnt, n_tr_total,
            uv_fb_store["Pure_Exp"]["cfg"]["tau_train"], "Pure_Exp", None,
            uv_fb_store["Pure_Exp"]["X_rt"], tgt_te, uv_fb_store["Pure_Exp"]["exp_n10"], f"{ds} PureExp_FairBoth"
        )

        ba_stats_wid = holm_ba_block(uvs_ml_s, uvs_pe_s)
        ba_stats_fb = holm_ba_block(uvs_ml_fb, uvs_pe_fb)
        out["v8_2_beyond_accuracy"][ds] = {
            "PureExp_10d_S": ba_pe_s,
            "ML_TrainOnly_S": ba_ml_s,
            "PureExp_FairBoth": ba_pe_fb,
            "ML_FairBoth": ba_ml_fb,
            "stats_widened_ML_vs_Exp": ba_stats_wid,
            "stats_fairboth_ML_vs_Exp": ba_stats_fb,
        }
        print(
            f"  [V8-2 BA Wid.S] {ds}: Exp9_S ARP={ba_pe_s['ARP@10']} vs ML_S ARP={ba_ml_s['ARP@10']} "
            f"({ba_stats_wid['ARP@10']['rel_diff_pct']:+.2f}%, pH={ba_stats_wid['ARP@10']['p_holm']:.2e})"
        )
        print(
            f"  [V8-2 BA FairBoth] {ds}: Exp9_FB ARP={ba_pe_fb['ARP@10']} vs ML_FB ARP={ba_ml_fb['ARP@10']} "
            f"({ba_stats_fb['ARP@10']['rel_diff_pct']:+.2f}%, pH={ba_stats_fb['ARP@10']['p_holm']:.2e})"
        )

        if ds == "Foursquare-TKY":
            macro_groups = {}
            for u, seq in enumerate(seqs):
                raw_cat = idx2rawcat.get(seq[-1][1], "UNKNOWN")
                macro = map_fsq_macro_category(raw_cat)
                macro_groups.setdefault(macro, []).append(u)
            cat_out = {}
            raw_p_cat = {}
            for macro, us_list in sorted(macro_groups.items(), key=lambda kv: -len(kv[1])):
                us = np.asarray(us_list, dtype=np.int32)
                st = paired_stat_test(uv_ml_s[us], uv_pe_s[us], n_boot=2000)
                cat_out[macro] = {
                    "n_users": int(len(us)),
                    "PureExp_10d_S": round(float(np.mean(uv_pe_s[us])), 4),
                    "ML_TrainOnly_S": round(float(np.mean(uv_ml_s[us])), 4),
                    "diff": st["abs_diff"],
                    "ci95_abs": st["ci95_abs"],
                    "p_wilcoxon": st["p_wilcoxon"],
                }
                raw_p_cat[macro] = st["p_wilcoxon"]
            ph_cat = holm_correction(raw_p_cat)
            for mk in cat_out:
                cat_out[mk]["p_holm_6"] = ph_cat[mk]
            w_ml_cat = sum(v["n_users"] * v["ML_TrainOnly_S"] for v in cat_out.values()) / 2293.0
            w_pe_cat = sum(v["n_users"] * v["PureExp_10d_S"] for v in cat_out.values()) / 2293.0
            assert abs(w_ml_cat - ml_lck_n10) < 0.01 and abs(w_pe_cat - pe_lck_n10) < 0.01
            out["v8_2_widened_categories"]["Foursquare-TKY"] = cat_out
            print("  [V8-2 FSQ Categories Widened tau_inf (ML_TrainOnly_S vs PureExp_10d_S)]:")
            for mk, mv in cat_out.items():
                print(f"    {mk:26s} n={mv['n_users']:4d} | diff={mv['diff']:+.2f} (p={mv['p_wilcoxon']:.3g}, pH={mv['p_holm_6']:.3g})")

        print(f"  Completed {ds} in {time.time() - t_ds:.1f}s", flush=True)

    # ======================================================================
    # V8-3: MovieLens-1M Widened Positional Inference Check (Optional 1)
    # ======================================================================
    print("\n" + "=" * 78)
    print("V8-3: MovieLens-1M WIDENED tau_inf CHECK (Masked)")
    print("=" * 78, flush=True)
    t_ml = time.time()
    ds_ml = "MovieLens-1M"
    seqs_ml, n_u_ml, n_i_ml = load_dataset(ds_ml)
    val_seqs_ml = build_val_sequences(seqs_ml)
    cfg_ml_base = ra_8k[ds_ml]["base_tale_cfg"]
    reg_ml = float(cfg_ml_base["reg_weight"])
    beta_ml = float(cfg_ml_base["beta"])
    win_ml = float(cfg_ml_base["window_days"])

    tc_val_ml = compute_causal_trend_counts(val_seqs_ml, window_days=win_ml)
    tc_te_ml = compute_causal_trend_counts(seqs_ml, window_days=win_ml)
    pre_val_ml = preextract_tale_pairs_with_pos(val_seqs_ml, 50, tc_val_ml)
    pre_te_ml = preextract_tale_pairs_with_pos(seqs_ml, 50, tc_te_ml)
    inf_val_ml = preextract_inf_data(val_seqs_ml, 50)
    inf_te_ml = preextract_inf_data(seqs_ml, 50)
    seen_bv_ml = prebuild_seen_batches(inf_val_ml["seen_sets"], 3000)
    seen_bt_ml = prebuild_seen_batches(inf_te_ml["seen_sets"], 3000)

    ml_tau_grid = [1.5, 3.0, 6.0, 12.0, 24.0, 50.0, None]
    ml_tau_lbls = ["1.5", "3", "6", "12", "24", "50", "inf"]
    X_val_ml = {l: build_X_inf_pos_vec(inf_val_ml, n_i_ml, t) for l, t in zip(ml_tau_lbls, ml_tau_grid)}
    X_te_ml = {l: build_X_inf_pos_vec(inf_te_ml, n_i_ml, t) for l, t in zip(ml_tau_lbls, ml_tau_grid)}

    pe_cfg_ml = ra_8k[ds_ml]["masked_results"]["Pure_Exp"]["best_cfg"]
    ml_cfg_ml = ra_8k[ds_ml]["masked_results"]["ML_Exact"]["best_cfg"]

    ml1m_res = {}
    ml1m_uv_best = {}
    for mname, kname, t_tr, kp in [
        ("Constant", "Constant", None, None),
        ("Pure_Exp", "Pure_Exp", pe_cfg_ml["tau_train"], None),
        ("ML_Exact", "ML_Exact", ml_cfg_ml["tau_train"], ml_cfg_ml["param"]),
    ]:
        wv = np.ones_like(pre_val_ml["src_dt"], dtype=np.float32) if kname == "Constant" else eval_temporal_kernel(pre_val_ml["src_dt"], t_tr, kname, kp)
        Pv_np, Pv_g, Kv, Kvd = fit_tale_gram_safe(pre_val_ml, n_i_ml, reg_ml, beta_ml, wv)
        val_curve = {}
        for l in ml_tau_lbls:
            (mn10, mr10), _ = eval_with_gram_fast(
                Pv_np, Pv_g, Kv, Kvd, X_val_ml[l], inf_val_ml["test_target"], inf_val_ml["seen_sets"], n_i_ml,
                eval_unmasked=False, seen_batches=seen_bv_ml
            )
            val_curve[l] = {"Masked_NDCG10": round(float(np.mean(mn10)), 4), "Masked_Recall10": round(float(np.mean(mr10)), 4)}
        del Pv_np, Pv_g, Kv, Kvd
        torch.cuda.empty_cache()

        wt_arr = np.ones_like(pre_te_ml["src_dt"], dtype=np.float32) if kname == "Constant" else eval_temporal_kernel(pre_te_ml["src_dt"], t_tr, kname, kp)
        Pt_np, Pt_g, Kt, Ktd = fit_tale_gram_safe(pre_te_ml, n_i_ml, reg_ml, beta_ml, wt_arr)
        test_curve = {}
        uv_by_l = {}
        for l in ml_tau_lbls:
            (mn10, mr10), _ = eval_with_gram_fast(
                Pt_np, Pt_g, Kt, Ktd, X_te_ml[l], inf_te_ml["test_target"], inf_te_ml["seen_sets"], n_i_ml,
                eval_unmasked=False, seen_batches=seen_bt_ml
            )
            test_curve[l] = {"Masked_NDCG10": round(float(np.mean(mn10)), 4), "Masked_Recall10": round(float(np.mean(mr10)), 4)}
            uv_by_l[l] = mn10
        del Pt_np, Pt_g, Kt, Ktd
        torch.cuda.empty_cache()

        best_l = max(ml_tau_lbls, key=lambda l: val_curve[l]["Masked_NDCG10"])
        ml1m_res[mname] = {
            "val_curve": val_curve,
            "test_curve": test_curve,
            "best_tau_inf": best_l,
            "val_best_test": test_curve[best_l],
            "default_6_test": test_curve["6"],
        }
        ml1m_uv_best[mname] = uv_by_l[best_l]
        print(
            f"  [ML-1M {mname:8s}] def(tau=6)={test_curve['6']['Masked_NDCG10']:.4f} | "
            f"wid_best(tau*={best_l})={test_curve[best_l]['Masked_NDCG10']:.4f}"
        )

    # Assert tau_inf=6 matches Table 7 Masked NDCG@10
    assert abs(ml1m_res["Constant"]["default_6_test"]["Masked_NDCG10"] - float(v4_p1["exp9_curves_and_constant"][ds_ml]["ML_vs_Constant"]["mean_b"])) < 0.01
    assert abs(ml1m_res["Pure_Exp"]["default_6_test"]["Masked_NDCG10"] - float(ra_8k[ds_ml]["masked_results"]["Pure_Exp"]["NDCG@10"])) < 0.01
    assert abs(ml1m_res["ML_Exact"]["default_6_test"]["Masked_NDCG10"] - float(ra_8k[ds_ml]["masked_results"]["ML_Exact"]["NDCG@10"])) < 0.01

    ml1m_res["ML_Exact_minus_Constant_widened"] = paired_stat_test(ml1m_uv_best["ML_Exact"], ml1m_uv_best["Constant"], n_boot=2000)
    ml1m_res["ML_Exact_minus_PureExp_widened"] = paired_stat_test(ml1m_uv_best["ML_Exact"], ml1m_uv_best["Pure_Exp"], n_boot=2000)
    out["v8_3_ml1m_widened_tau_inf"] = ml1m_res
    print(f"  [ML-1M Widened ML - Constant] diff={ml1m_res['ML_Exact_minus_Constant_widened']['abs_diff']:+.4f} pp (p={ml1m_res['ML_Exact_minus_Constant_widened']['p_wilcoxon']:.3e})")
    print(f"  Completed ML-1M check in {time.time() - t_ml:.1f}s", flush=True)

    out["elapsed_sec"] = round(time.time() - t0_all, 2)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} in {out['elapsed_sec']:.1f}s!", flush=True)


if __name__ == "__main__":
    run_v8_all()
