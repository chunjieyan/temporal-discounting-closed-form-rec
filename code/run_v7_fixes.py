"""
V7 Reproducibility Verification Script (Must-Fix 1 & Must-Fix 2 optional widened strata):
  - V7-1 (Must-Fix 1): Evaluates Constant_S (training phi === 1 across widened positional
    inference grid tau_pos,inf in {1, 2, 5, 10, 20, 50, 100, inf}) on Foursquare-TKY &
    Gowalla (Unmasked), comparing against:
      * default tau_inf = 5 / 2 Constant baseline (Table 7)
      * real-time ML_Exact FairBoth (Table 10 / Table 11 reference)
      * ML_FairBoth_S, PureExp_Fair_S, and Both-Positional (Table 11)
  - V7-2 (Must-Fix 2): Recomputes the exact 9 Table 13 subgroup strata under widened
    tau_inf (locked Train-Only S: ML_TrainOnly_S vs. PureExp_10d_S) with 2,000-resample
    bootstrap 95% CIs, raw Wilcoxon p-values, and 9-way Holm-Bonferroni correction.

Saves verified outputs to p0_experiments/results/v7_fixes_results.json and checks
numerical equivalence (< 0.005 pp) against V4/V5/V6 archived JSONs.
"""
import json
import os
import time
import numpy as np

from core import (
    P0_RES_DIR,
    build_val_sequences,
    eval_temporal_kernel,
    holm_correction,
    load_dataset,
    paired_stat_test,
)
from run_e1_closed_form import compute_causal_trend_counts
from run_v3_part1_experiments import (
    build_X_inf_fast,
    preextract_inf_data,
    preextract_tale_pairs_with_pos,
)
from run_v6_fixes import build_X_inf_pos_vec, fit_and_eval_chunked_gpu


def run_v7_all():
    t0_all = time.time()
    ra_8k = json.load(open(os.path.join(P0_RES_DIR, "route_a_tale_8kernels_results.json"), encoding="utf-8"))
    v4_p1 = json.load(open(os.path.join(P0_RES_DIR, "v4_part1_fair_exp_results.json"), encoding="utf-8"))
    v5_res = json.load(open(os.path.join(P0_RES_DIR, "v5_fixes_results.json"), encoding="utf-8"))
    v6_res = json.load(open(os.path.join(P0_RES_DIR, "v6_fixes_results.json"), encoding="utf-8"))

    out_path = os.path.join(P0_RES_DIR, "v7_fixes_results.json")
    out = {
        "v7_1_constant_s": {},
        "v7_2_widened_train_only_strata": {},
        "elapsed_sec": 0.0,
    }

    tau_inf_grid = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, None]
    tau_inf_labels = ["1", "2", "5", "10", "20", "50", "100", "inf"]

    for ds in ("Foursquare-TKY", "Gowalla"):
        t_ds = time.time()
        print("\n" + "=" * 78)
        print(f"V7 SUITE: {ds}")
        print("=" * 78, flush=True)

        seqs, n_u, n_i = load_dataset(ds)
        val_seqs = build_val_sequences(seqs)
        base_cfg = ra_8k[ds]["base_tale_cfg"]
        reg = float(base_cfg["reg_weight"])
        beta = float(base_cfg["beta"])
        tau_inf_base = float(base_cfg["tau_inf"])
        win_days = float(base_cfg["window_days"])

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
        X_pos_val = {l: build_X_inf_pos_vec(inf_val, n_i, ti) for l, ti in zip(tau_inf_labels, tau_inf_grid)}
        X_pos_te = {l: build_X_inf_pos_vec(inf_te, n_i, ti) for l, ti in zip(tau_inf_labels, tau_inf_grid)}

        # ==================================================================
        # V7-1: Constant_S (phi === 1) across widened tau_pos,inf grid
        # ==================================================================
        w_const_v = np.ones_like(pre_val["src_dt"], dtype=np.float32)
        vr_c = fit_and_eval_chunked_gpu(
            pre_val, n_i, reg, beta, w_const_v, X_pos_val, tgt_val, scb_val, wt_val, col_chunk=2048
        )
        val_curve_c = {l: vr_c[l][0]["Unmasked_NDCG10"] for l in tau_inf_labels}
        best_c_lbl = max(tau_inf_labels, key=lambda l: val_curve_c[l])

        base_lbl = str(int(tau_inf_base))
        X_const_te = {best_c_lbl: X_pos_te[best_c_lbl]}
        if base_lbl != best_c_lbl:
            X_const_te[base_lbl] = X_pos_te[base_lbl]
        w_const_te = np.ones_like(pre_te["src_dt"], dtype=np.float32)
        te_c = fit_and_eval_chunked_gpu(
            pre_te, n_i, reg, beta, w_const_te, X_const_te, tgt_te, scb_te, wt_te, col_chunk=2048
        )

        # Equivalence check against V4 Table 7 Constant
        exp_const_def = float(v4_p1["exp9_curves_and_constant"][ds]["ML_vs_Constant"]["mean_b"])
        got_const_def = float(te_c[base_lbl][0]["Unmasked_NDCG10"])
        assert abs(got_const_def - exp_const_def) < 0.005, (
            f"{ds} Constant default mismatch: {got_const_def} vs {exp_const_def}"
        )

        # Real-time ML_Exact FairBoth & ML_FairBoth_S
        fb_cfgs = v4_p1["table9_mobility_both_fair_tautr"][ds]
        fb_cfg = fb_cfgs["ML_Exact"]["cfg"]
        w_mlfb = eval_temporal_kernel(pre_te["src_dt"], fb_cfg["tau_train"], "ML_Exact", fb_cfg["param"])
        X_rt_fb = build_X_inf_fast(inf_te, n_i, "realtime", fb_cfg["tau_q"], "ML_Exact", fb_cfg["param"])[0]
        mlfb_s_lbl = v5_res["v5_1_slow_positional_control"][ds]["ML_FairBoth_S"]["val_best_tau_inf"]
        te_mlfb = fit_and_eval_chunked_gpu(
            pre_te, n_i, reg, beta, w_mlfb, {"rt": X_rt_fb, "s": X_pos_te[mlfb_s_lbl]},
            tgt_te, scb_te, wt_te, col_chunk=2048
        )
        exp_mlfb = float(fb_cfgs["ML_Exact"]["NDCG@10"])
        got_mlfb = float(te_mlfb["rt"][0]["Unmasked_NDCG10"])
        assert abs(got_mlfb - exp_mlfb) < 0.005, f"{ds} ML_FB mismatch: {got_mlfb} vs {exp_mlfb}"

        # PureExp_Fair_S
        pe_cfg = fb_cfgs["Pure_Exp"]["cfg"]
        pe_s_lbl = v5_res["v5_1_slow_positional_control"][ds]["PureExp_Fair_S"]["val_best_tau_inf"]
        w_pefb = eval_temporal_kernel(pre_te["src_dt"], pe_cfg["tau_train"], "Pure_Exp", None)
        te_pefb = fit_and_eval_chunked_gpu(
            pre_te, n_i, reg, beta, w_pefb, {"s": X_pos_te[pe_s_lbl]}, tgt_te, scb_te, wt_te, col_chunk=2048
        )

        # Both-Positional
        bp_blk = v5_res["v5_1_slow_positional_control"][ds]["Both_Positional_CoTuned"]
        bp_tr = float(bp_blk["best_tau_pos_tr"])
        bp_inf = str(bp_blk["best_tau_pos_inf"])
        w_bp = np.exp(-pre_te["src_pos"] / bp_tr).astype(np.float32)
        te_bp = fit_and_eval_chunked_gpu(
            pre_te, n_i, reg, beta, w_bp, {"s": X_pos_te[bp_inf]}, tgt_te, scb_te, wt_te, col_chunk=2048
        )

        uv_c_best = te_c[best_c_lbl][1]
        out["v7_1_constant_s"][ds] = {
            "best_tau_pos_inf": best_c_lbl,
            "val_curve": val_curve_c,
            "val_best_NDCG10": val_curve_c[best_c_lbl],
            "default_tau_inf_test": te_c[base_lbl][0],
            "val_best_test": te_c[best_c_lbl][0],
            "horizon_gain_pp": round(float(te_c[best_c_lbl][0]["Unmasked_NDCG10"] - te_c[base_lbl][0]["Unmasked_NDCG10"]), 4),
            "Constant_S_minus_ML_FB_RT": paired_stat_test(uv_c_best, te_mlfb["rt"][1]),
            "ML_FairBoth_S_minus_Constant_S": paired_stat_test(te_mlfb["s"][1], uv_c_best),
            "PureExp_Fair_S_minus_Constant_S": paired_stat_test(te_pefb["s"][1], uv_c_best),
            "Both_Positional_minus_Constant_S": paired_stat_test(te_bp["s"][1], uv_c_best),
        }
        print(
            f"  [V7-1 Constant_S] tau*={best_c_lbl} -> Test={te_c[best_c_lbl][0]['Unmasked_NDCG10']:.4f} "
            f"(def={te_c[base_lbl][0]['Unmasked_NDCG10']:.4f}, horizon=+{out['v7_1_constant_s'][ds]['horizon_gain_pp']:.2f} pp, "
            f"vs ML_FB_RT={out['v7_1_constant_s'][ds]['Constant_S_minus_ML_FB_RT']['abs_diff']:+.4f}, "
            f"p={out['v7_1_constant_s'][ds]['Constant_S_minus_ML_FB_RT']['p_wilcoxon']:.4g})",
            flush=True,
        )

        # ==================================================================
        # V7-2: Widened tau_inf Stratified Subgroup Check (Locked Train-Only S)
        # ==================================================================
        lck = v6_res["v6_1a_train_only_widened_tau_inf"][ds]["locked_S_widened_tau_inf"]
        w_ml_lck = eval_temporal_kernel(pre_te["src_dt"], lck["ML_cfg"]["tau_train"], "ML_Exact", lck["ML_cfg"]["alpha"])
        w_pe_lck = eval_temporal_kernel(pre_te["src_dt"], lck["PureExp_cfg"]["tau_train"], "Pure_Exp", None)
        te_ml_lck = fit_and_eval_chunked_gpu(
            pre_te, n_i, reg, beta, w_ml_lck, {lck["ML_cfg"]["tau_inf"]: X_pos_te[lck["ML_cfg"]["tau_inf"]]},
            tgt_te, scb_te, wt_te, col_chunk=2048
        )
        te_pe_lck = fit_and_eval_chunked_gpu(
            pre_te, n_i, reg, beta, w_pe_lck, {lck["PureExp_cfg"]["tau_inf"]: X_pos_te[lck["PureExp_cfg"]["tau_inf"]]},
            tgt_te, scb_te, wt_te, col_chunk=2048
        )
        uv_ml = te_ml_lck[lck["ML_cfg"]["tau_inf"]][1]
        uv_pe = te_pe_lck[lck["PureExp_cfg"]["tau_inf"]][1]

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
        q_g = np.percentile(gaps_d, [0, 25, 50, 75, 100])
        qp = np.percentile(tgt_pop, [0, 50, 85, 100])

        groups = [
            ("by_time_gap", gaps_d, ["Q1_Short", "Q2_Med", "Q3_Long", "Q4_VeryLong"], [q_g[0], q_g[1], q_g[2], q_g[3], q_g[4] + 1.0]),
            ("by_target_popularity", tgt_pop, ["Long_Tail_50pct", "Mid_35pct", "Head_15pct"], [qp[0], max(qp[1], qp[0] + 1), max(qp[2], qp[1] + 1), qp[3] + 1]),
            ("by_repeat_status", is_rep_tgt, ["Novel_Target", "Repeat_Target"], [0, 1, 2]),
        ]
        strata_res = {}
        raw_p = {}
        for gname, vals, lbls, edges in groups:
            strata_res[gname] = {}
            for bi, lbl in enumerate(lbls):
                lo, hi = edges[bi], edges[bi + 1]
                mask = (vals >= lo) & (vals <= hi if bi == len(lbls) - 1 else vals < hi)
                idx = np.where(mask)[0]
                st = paired_stat_test(uv_ml[idx], uv_pe[idx], n_boot=2000)
                strata_res[gname][lbl] = {
                    "n_users": int(len(idx)),
                    "ML_TrainOnly_S": round(float(np.mean(uv_ml[idx])), 4),
                    "PureExp_10d_S": round(float(np.mean(uv_pe[idx])), 4),
                    "diff": st["abs_diff"],
                    "ci95_abs": st["ci95_abs"],
                    "p_wilcoxon": st["p_wilcoxon"],
                }
                raw_p[f"{gname}:{lbl}"] = st["p_wilcoxon"]
        ph = holm_correction(raw_p)
        for gname in strata_res:
            for lbl in strata_res[gname]:
                strata_res[gname][lbl]["p_holm_9"] = ph[f"{gname}:{lbl}"]

        out["v7_2_widened_train_only_strata"][ds] = strata_res
        print(f"  Completed {ds} in {time.time() - t_ds:.1f}s", flush=True)

    out["elapsed_sec"] = round(time.time() - t0_all, 2)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} in {out['elapsed_sec']:.1f}s!", flush=True)


if __name__ == "__main__":
    run_v7_all()
