"""
V4 Stage 1 Complete Recomputation Script:
  1A. Full 9-tau Pure_Exp validation & test curves across all 7 datasets (Masked & Unmasked)
      + Constant kernel (phi === 1) across all 7 datasets (with Holm-corrected tests vs ML_Exact & Pure_Exp).
  1B. Recomputed Table 7 (paired Wilcoxon + Holm-Bonferroni across 7 primary rivals + Constant)
      strictly against 9-tau-tuned Pure_Exp.
  1C. Recomputed Table 9 (Train-Only / Inference-Only / Both) with 9-tau Pure_Exp (including full
      9x9=81 grid for Pure_Exp Both!) and explicit 9-tau inference grid for all kernels, recording
      validation NDCG@10 and validation-selected winning regime per dataset.
  1D. Recomputed Tables 11 (Stratified), 12 (User Heterogeneity + Holm across 7 datasets),
      13 (Foursquare-TKY Venue Categories with exact small-n Wilcoxon + Holm correction + full
      121-to-6 category table for Appendix D), and 14 (Beyond-Accuracy Audit) strictly against
      9-tau-tuned Pure_Exp, with programmatic weighted-sum cross-checks.
"""
import os
import gc
import time
import json
import math
from collections import Counter, defaultdict
import numpy as np
import scipy.sparse as sp
import torch

from core import (
    P0_DIR,
    P0_RES_DIR,
    ALL_DATASET_PATHS,
    FINE_TS_DATASETS,
    eval_temporal_kernel,
    load_dataset,
    build_val_sequences,
    paired_stat_test,
    holm_correction,
    _csr_to_torch_gpu,
)
from run_e1_closed_form import compute_causal_trend_counts
from run_a2_tale_kernels_complete import preextract_tale_pairs
from run_v3_part1_experiments import (
    preextract_tale_pairs_with_pos,
    free_gram,
    preextract_inf_data,
    build_X_inf_fast,
    compute_user_temporal_stats,
    assign_quartiles,
    bootstrap_spearman,
    map_fsq_macro_category,
    load_fsq_item_categories,
    get_param_grid,
)
from v4_helpers import (
    fit_tale_gram_safe,
    run_tale_kernel_safe,
    get_tale_top10_safe,
    build_W_dense_fast,
    eval_with_gram_fast,
    eval_with_W_fast,
    prebuild_seen_batches,
)
from run_v3_part2_widened_grid_and_osc import get_tau_grids
from run_v3_part2_p03_repeat_baselines import build_actr_log1p_sparse
from run_v3_part3_beyond_accuracy import get_actr_top10, compute_beyond_accuracy


DATASETS = [
    "MovieLens-1M",
    "KuaiRec",
    "Amazon_Toys",
    "Amazon_Beauty",
    "Amazon_Sports",
    "Foursquare-TKY",
    "Gowalla",
]
UNMASKED_DS = {"KuaiRec", "Foursquare-TKY", "Gowalla"}
KERNELS_ALL = [
    "Pure_Exp",
    "TALE_Clipped",
    "Simple_PowerLaw",
    "Stretched_Exp",
    "Log_Decay",
    "Multi_Exp_K4",
    "Multi_Exp_K8",
    "ML_Exact",
]
KERNELS_P01 = ["Pure_Exp", "TALE_Clipped", "ML_Exact", "Log_Decay"]


def stratify_bins(uv_a, uv_b, uv_tale, vals, labels, edges):
    out = {}
    for b_i, lbl in enumerate(labels):
        lo, hi = edges[b_i], edges[b_i + 1]
        mask = (vals >= lo) & (vals <= hi if b_i == len(labels) - 1 else vals < hi)
        idx = np.where(mask)[0]
        if len(idx) < 20:
            continue
        st_e = paired_stat_test(uv_a[idx], uv_b[idx], n_boot=2000)
        st_t = paired_stat_test(uv_a[idx], uv_tale[idx], n_boot=2000)
        out[lbl] = {
            "n_users": int(len(idx)),
            "ML_Exact": round(float(np.mean(uv_a[idx])), 4),
            "Pure_Exp_9tau": round(float(np.mean(uv_b[idx])), 4),
            "TALE_Clipped": round(float(np.mean(uv_tale[idx])), 4),
            "ML_minus_Exp9": st_e["abs_diff"],
            "ML_minus_Exp9_ci95": st_e["ci95_abs"],
            "ML_minus_TALE": st_t["abs_diff"],
            "ML_minus_TALE_ci95": st_t["ci95_abs"],
        }
    return out


def run_all():
    t0_all = time.time()
    ra_8k = json.load(open(os.path.join(P0_RES_DIR, "route_a_tale_8kernels_results.json"), encoding="utf-8"))
    v3_p2_p03 = json.load(open(os.path.join(P0_RES_DIR, "v3_part2_p03_results.json"), encoding="utf-8"))
    out_path = os.path.join(P0_RES_DIR, "v4_part1_fair_exp_results.json")

    results = {
        "exp9_curves_and_constant": {},
        "table7_wilcoxon_vs_exp9": {},
        "table9_p01_9tau": {},
        "table11_stratified_vs_exp9": {},
        "table12_user_het_vs_exp9": {},
        "table13_fsq_categories_vs_exp9": {},
        "table14_beyond_accuracy_vs_exp9": {},
        "meta_checks": {},
    }
    if os.path.exists(out_path):
        try:
            saved = json.load(open(out_path, encoding="utf-8"))
            for k in results:
                if k in saved and isinstance(saved[k], dict):
                    results[k].update(saved[k])
        except Exception:
            pass

    quart_adapt_pvals_raw = {}

    for ds in DATASETS:
        if ds in results["table14_beyond_accuracy_vs_exp9"]:
            quart_adapt_pvals_raw[ds] = results["table12_user_het_vs_exp9"][ds]["gap_quartile_adaptive_vs_global"]["p_wilcoxon"]
            print(f"[Skip] {ds} already completed in {out_path}", flush=True)
            continue
        t_ds = time.time()
        print("\n" + "=" * 78)
        print(f"V4 STAGE 1: {ds}")
        print("=" * 78, flush=True)

        seqs, n_u, n_i = load_dataset(ds)
        val_seqs = build_val_sequences(seqs)
        is_fine = ds in FINE_TS_DATASETS
        eval_unm = ds in UNMASKED_DS
        prim_mode = "unmasked" if ds in ("Foursquare-TKY", "Gowalla") else "masked"
        prim_unm = prim_mode == "unmasked"

        base_cfg = ra_8k[ds]["base_tale_cfg"]
        reg = float(base_cfg["reg_weight"])
        beta = float(base_cfg["beta"])
        tau_inf = float(base_cfg["tau_inf"])
        win_days = float(base_cfg["window_days"])
        tau0 = float(base_cfg["tau0"])

        tc_te = compute_causal_trend_counts(seqs, window_days=win_days)
        tc_val = compute_causal_trend_counts(val_seqs, window_days=win_days)
        pre_te = preextract_tale_pairs_with_pos(seqs, 50, tc_te)
        pre_val = preextract_tale_pairs_with_pos(val_seqs, 50, tc_val)
        inf_pre_te = preextract_inf_data(seqs, 50)
        inf_pre_val = preextract_inf_data(val_seqs, 50)

        tau_3, exp_9 = get_tau_grids(ds, tau0, is_fine)
        exp_9 = [float(x) for x in exp_9]

        # ------------------------------------------------------------------
        # 1A: Full 9-tau Pure_Exp val + test curves (also records 9x9 Pure_Exp Both val grid!) & Constant
        # ------------------------------------------------------------------
        modes_list = ["masked", "unmasked"] if eval_unm else ["masked"]
        pure_exp_curve = {"tau_grid": exp_9, "masked": {}, "unmasked": {} if eval_unm else None}
        best_exp9_val = {"masked": -1.0, "unmasked": -1.0}
        best_exp9_tau = {"masked": None, "unmasked": None}
        best_exp_both_val = {m: -1.0 for m in modes_list}
        best_exp_both_cfg = {}

        X_pos_val, tgt_pos_val, seen_pos_val = build_X_inf_fast(inf_pre_val, n_i, "positional", tau_inf)
        X_pos_te, tgt_pos_te, seen_pos_te = build_X_inf_fast(inf_pre_te, n_i, "positional", tau_inf)
        bu_ds = 1500 if n_i > 10000 else 3000
        seen_b_val = prebuild_seen_batches(seen_pos_val, bu_ds)
        seen_b_te = prebuild_seen_batches(seen_pos_te, bu_ds)

        for tt in exp_9:
            w_val_e = eval_temporal_kernel(pre_val["src_dt"], tt, "Pure_Exp", None)
            Pv_np, Pv_g, Kv, Kvd = fit_tale_gram_safe(pre_val, n_i, reg, beta, w_val_e)
            Wv_np, Wv_g = build_W_dense_fast(Pv_np, Pv_g, Kvd)
            free_gram(Pv_np, Pv_g, Kv, Kvd)
            (mn_pv, mr_pv), (un_pv, ur_pv) = eval_with_W_fast(
                Wv_np, Wv_g, X_pos_val, tgt_pos_val, seen_pos_val, n_i, eval_unm, seen_batches=seen_b_val
            )
            mv_n10, mv_r10 = round(float(np.mean(mn_pv)), 4), round(float(np.mean(mr_pv)), 4)
            if eval_unm:
                mvu_n10, mvu_r10 = round(float(np.mean(un_pv)), 4), round(float(np.mean(ur_pv)), 4)
            for tq in exp_9:
                Xv, tgtv, seenv = build_X_inf_fast(inf_pre_val, n_i, "realtime", tq, "Pure_Exp", None)
                (mn_b, _), (un_b, _) = eval_with_W_fast(
                    Wv_np, Wv_g, Xv, tgtv, seenv, n_i, eval_unm, seen_batches=seen_b_val
                )
                sc_m = float(np.mean(mn_b))
                if sc_m > best_exp_both_val["masked"]:
                    best_exp_both_val["masked"] = sc_m
                    best_exp_both_cfg["masked"] = {"tau_train": tt, "tau_q": tq, "param": None, "val_NDCG10": round(sc_m, 4)}
                if eval_unm:
                    sc_u = float(np.mean(un_b))
                    if sc_u > best_exp_both_val["unmasked"]:
                        best_exp_both_val["unmasked"] = sc_u
                        best_exp_both_cfg["unmasked"] = {"tau_train": tt, "tau_q": tq, "param": None, "val_NDCG10": round(sc_u, 4)}
            del Wv_np, Wv_g
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            mt, uvt, mtu, uvu = run_tale_kernel_safe(
                seqs, n_i, 50, reg, tt, "Pure_Exp", None, beta, tau_inf, tc_te, eval_unmasked=eval_unm, pre=pre_te
            )
            pure_exp_curve["masked"][str(tt)] = {
                "tau": tt,
                "val_NDCG10": mv_n10, "val_Recall10": mv_r10,
                "test_NDCG10": mt["NDCG@10"], "test_Recall10": mt["Recall@10"],
            }
            if mv_n10 > best_exp9_val["masked"]:
                best_exp9_val["masked"] = mv_n10
                best_exp9_tau["masked"] = tt
                best_exp9_te_m = (mt, uvt["NDCG@10"])
            if eval_unm:
                pure_exp_curve["unmasked"][str(tt)] = {
                    "tau": tt,
                    "val_NDCG10": mvu_n10, "val_Recall10": mvu_r10,
                    "test_NDCG10": mtu["NDCG@10"], "test_Recall10": mtu["Recall@10"],
                }
                if mvu_n10 > best_exp9_val["unmasked"]:
                    best_exp9_val["unmasked"] = mvu_n10
                    best_exp9_tau["unmasked"] = tt
                    best_exp9_te_u = (mtu, uvu["NDCG@10"])
            print(f"    [1A tau={tt:.4g}] mv={mv_n10:.3f} mt={mt['NDCG@10']:.3f}" + (f" mvu={mvu_n10:.3f} mtu={mtu['NDCG@10']:.3f}" if eval_unm else ""), flush=True)

        exp9_summary = {}
        exp9_uv = {}
        mt_e9m, uvt_e9m_vec = best_exp9_te_m
        mt_e9m["best_cfg"] = {"tau_train": best_exp9_tau["masked"], "param": None}
        mt_e9m["val_NDCG10"] = best_exp9_val["masked"]
        exp9_summary["masked"] = mt_e9m
        exp9_uv["masked"] = uvt_e9m_vec
        if eval_unm:
            mtu_e9m, uvu_e9m_vec = best_exp9_te_u
            mtu_e9m["best_cfg"] = {"tau_train": best_exp9_tau["unmasked"], "param": None}
            mtu_e9m["val_NDCG10"] = best_exp9_val["unmasked"]
            exp9_summary["unmasked"] = mtu_e9m
            exp9_uv["unmasked"] = uvu_e9m_vec

        # Evaluate Constant kernel (phi === 1)
        mv_c, _, mvu_c, _ = run_tale_kernel_safe(
            val_seqs, n_i, 50, reg, 1.0, "Constant", None, beta, tau_inf, tc_val, eval_unmasked=eval_unm, pre=pre_val
        )
        mt_c, uvt_c, mtu_c, uvu_c = run_tale_kernel_safe(
            seqs, n_i, 50, reg, 1.0, "Constant", None, beta, tau_inf, tc_te, eval_unmasked=eval_unm, pre=pre_te
        )
        mt_c["val_NDCG10"] = mv_c["NDCG@10"]
        const_summary = {"masked": mt_c}
        const_uv = {"masked": uvt_c["NDCG@10"]}
        if eval_unm:
            mtu_c["val_NDCG10"] = mvu_c["NDCG@10"]
            const_summary["unmasked"] = mtu_c
            const_uv["unmasked"] = uvu_c["NDCG@10"]

        print(
            f"  [1A {ds}] Constant M={mt_c['NDCG@10']:.4f} | Pure_Exp(9-tau) M={mt_e9m['NDCG@10']:.4f} (tau*={best_exp9_tau['masked']:.4g})"
            + (f" || Const U={mtu_c['NDCG@10']:.4f} | Pure_Exp(9-tau) U={mtu_e9m['NDCG@10']:.4f} (tau*={best_exp9_tau['unmasked']:.4g})" if eval_unm else ""),
            flush=True,
        )

        # Save Pure_Exp(9-tau) + Constant results and also run Table 7 rivals cleanly
        # Get per-user vectors for all 7 non-Exp Table 6 kernels + Constant + Pure_Exp(9-tau) in primary mode
        uv_prim_kernels = {"Pure_Exp_9tau": exp9_uv[prim_mode], "Constant": const_uv[prim_mode]}
        mode_k = "unmasked_results" if prim_unm else "masked_results"
        for kn in ("TALE_Clipped", "Simple_PowerLaw", "Stretched_Exp", "Log_Decay", "Multi_Exp_K4", "Multi_Exp_K8", "ML_Exact"):
            cfg = ra_8k[ds][mode_k][kn]["best_cfg"]
            mt_k, uvt_k, mtu_k, uvu_k = run_tale_kernel_safe(
                seqs, n_i, 50, reg, cfg["tau_train"], kn, cfg["param"], beta, tau_inf, tc_te, eval_unmasked=prim_unm, pre=pre_te
            )
            uv_prim_kernels[kn] = (uvu_k if prim_unm else uvt_k)["NDCG@10"]
            # Check exact reproduction against Table 6
            obs = (mtu_k if prim_unm else mt_k)["NDCG@10"]
            assert abs(obs - ra_8k[ds][mode_k][kn]["NDCG@10"]) < 1e-3, f"Mismatch {ds} {kn}: {obs} vs {ra_8k[ds][mode_k][kn]['NDCG@10']}"

        # Statistical tests for Constant vs Pure_Exp_9tau & ML_Exact in primary mode
        st_ml_const = paired_stat_test(uv_prim_kernels["ML_Exact"], uv_prim_kernels["Constant"])
        st_exp_const = paired_stat_test(uv_prim_kernels["Pure_Exp_9tau"], uv_prim_kernels["Constant"])

        # Table 7: ML_Exact vs 7 Table-6 rivals (using 9-tau Pure_Exp) + Constant
        rivals_t7 = ["Pure_Exp_9tau", "TALE_Clipped", "Simple_PowerLaw", "Stretched_Exp", "Log_Decay", "Multi_Exp_K4", "Multi_Exp_K8", "Constant"]
        t7_raw = {rv: paired_stat_test(uv_prim_kernels["ML_Exact"], uv_prim_kernels[rv]) for rv in rivals_t7}
        p_t7_all = holm_correction({rv: t7_raw[rv]["p_wilcoxon"] for rv in rivals_t7})
        # Also keep 7-rival Holm correction matching original Table 7 scope (excluding Constant)
        rivals_7 = ["Pure_Exp_9tau", "TALE_Clipped", "Simple_PowerLaw", "Stretched_Exp", "Log_Decay", "Multi_Exp_K4", "Multi_Exp_K8"]
        p_t7_7 = holm_correction({rv: t7_raw[rv]["p_wilcoxon"] for rv in rivals_7})
        for rv in rivals_t7:
            t7_raw[rv]["p_holm_8"] = p_t7_all[rv]
            t7_raw[rv]["p_holm_7"] = p_t7_7.get(rv)

        results["exp9_curves_and_constant"][ds] = {
            "tau_grids": {"tau_3": tau_3, "pure_exp_9": exp_9},
            "pure_exp_9_curve": pure_exp_curve,
            "pure_exp_9_summary": exp9_summary,
            "constant_summary": const_summary,
            "primary_mode": prim_mode,
            "ML_vs_Constant": st_ml_const,
            "Pure_Exp9_vs_Constant": st_exp_const,
        }
        results["table7_wilcoxon_vs_exp9"][ds] = {
            "mode": prim_mode,
            "stats": t7_raw,
        }
        print(
            f"  [1B {ds}] ML_Exact vs Pure_Exp(9-tau): d={t7_raw['Pure_Exp_9tau']['abs_diff']:+.4f} "
            f"({t7_raw['Pure_Exp_9tau']['rel_diff_pct']:+.2f}%), p_holm_7={t7_raw['Pure_Exp_9tau']['p_holm_7']:.3e} | "
            f"ML vs Const: d={st_ml_const['abs_diff']:+.4f}, p={st_ml_const['p_wilcoxon']:.3e}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # 1C: Table 9 (Train-Only, Inference-Only, Both) with 9-tau grids!
        # ------------------------------------------------------------------
        p01_per_user = {m: {"Train-Only": {}, "Inference-Only": {}, "Both": {}} for m in modes_list}
        p01_summary = {m: {"Train-Only": {}, "Inference-Only": {}, "Both": {}} for m in modes_list}

        # (i) Inference-Only: one positional training Gram on val + test; sweep inference 9-tau exp_9!
        w_pos_val = np.exp(-(pre_val["src_pos"] - 1.0) / max(tau_inf, 1e-9))
        P_v_np, P_v_g, K_v, Kd_v = fit_tale_gram_safe(pre_val, n_i, reg, beta, w_pos_val)
        W_v_np, W_v_g = build_W_dense_fast(P_v_np, P_v_g, Kd_v)
        free_gram(P_v_np, P_v_g, K_v, Kd_v)
        inf_best = {m: {} for m in modes_list}
        for kn in KERNELS_P01:
            pgrid = get_param_grid(kn)
            best_v = {m: -1.0 for m in modes_list}
            for param in pgrid:
                for tq in exp_9:
                    Xv, tgtv, seenv = build_X_inf_fast(inf_pre_val, n_i, "realtime", tq, kn, param)
                    (mn10, _), (un10, _) = eval_with_W_fast(
                        W_v_np, W_v_g, Xv, tgtv, seenv, n_i, eval_unm, seen_batches=seen_b_val
                    )
                    sc_m = float(np.mean(mn10))
                    if sc_m > best_v["masked"]:
                        best_v["masked"] = sc_m
                        inf_best["masked"][kn] = {"tau_q": tq, "param": param, "val_NDCG10": round(sc_m, 4)}
                    if eval_unm:
                        sc_u = float(np.mean(un10))
                        if sc_u > best_v["unmasked"]:
                            best_v["unmasked"] = sc_u
                            inf_best["unmasked"][kn] = {"tau_q": tq, "param": param, "val_NDCG10": round(sc_u, 4)}
        del W_v_np, W_v_g
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        w_pos_te = np.exp(-(pre_te["src_pos"] - 1.0) / max(tau_inf, 1e-9))
        P_t_np, P_t_g, K_t, Kd_t = fit_tale_gram_safe(pre_te, n_i, reg, beta, w_pos_te)
        W_t_np, W_t_g = build_W_dense_fast(P_t_np, P_t_g, Kd_t)
        free_gram(P_t_np, P_t_g, K_t, Kd_t)
        for kn in KERNELS_P01:
            for mode in modes_list:
                cfg = inf_best[mode][kn]
                Xt, tgtt, seent = build_X_inf_fast(inf_pre_te, n_i, "realtime", cfg["tau_q"], kn, cfg["param"])
                (mn10, mr10), (un10, ur10) = eval_with_W_fast(
                    W_t_np, W_t_g, Xt, tgtt, seent, n_i, eval_unmasked=(mode == "unmasked"), seen_batches=seen_b_te
                )
                n10 = un10 if mode == "unmasked" else mn10
                r10 = ur10 if mode == "unmasked" else mr10
                p01_per_user[mode]["Inference-Only"][kn] = n10
                p01_summary[mode]["Inference-Only"][kn] = {
                    "NDCG@10": round(float(np.mean(n10)), 4),
                    "Recall@10": round(float(np.mean(r10)), 4),
                    "val_NDCG10": cfg["val_NDCG10"],
                    "cfg": cfg,
                }
        del W_t_np, W_t_g
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # (ii) Pure_Exp Train-Only & Both (reusing 9x9 validation grid already computed in 1A!)
        for mode in modes_list:
            p01_per_user[mode]["Train-Only"]["Pure_Exp"] = exp9_uv[mode]
            p01_summary[mode]["Train-Only"]["Pure_Exp"] = {
                "NDCG@10": exp9_summary[mode]["NDCG@10"],
                "Recall@10": exp9_summary[mode]["Recall@10"],
                "val_NDCG10": exp9_summary[mode]["val_NDCG10"],
                "cfg": {"tau_train": best_exp9_tau[mode], "tau_inf_pos": tau_inf, "param": None},
            }

        # Test Pure_Exp Both for each mode
        for mode in modes_list:
            bcfg = best_exp_both_cfg[mode]
            w_te_e = eval_temporal_kernel(pre_te["src_dt"], bcfg["tau_train"], "Pure_Exp", None)
            P_t_np, P_t_g, K_t, Kd_t = fit_tale_gram_safe(pre_te, n_i, reg, beta, w_te_e)
            Xt, tgtt, seent = build_X_inf_fast(inf_pre_te, n_i, "realtime", bcfg["tau_q"], "Pure_Exp", None)
            (mn10, mr10), (un10, ur10) = eval_with_gram_fast(
                P_t_np, P_t_g, K_t, Kd_t, Xt, tgtt, seent, n_i, eval_unmasked=(mode == "unmasked"), seen_batches=seen_b_te
            )
            free_gram(P_t_np, P_t_g, K_t, Kd_t)
            n10 = un10 if mode == "unmasked" else mn10
            r10 = ur10 if mode == "unmasked" else mr10
            p01_per_user[mode]["Both"]["Pure_Exp"] = n10
            p01_summary[mode]["Both"]["Pure_Exp"] = {
                "NDCG@10": round(float(np.mean(n10)), 4),
                "Recall@10": round(float(np.mean(r10)), 4),
                "val_NDCG10": bcfg["val_NDCG10"],
                "cfg": bcfg,
            }

        # (iii) Heavy-tailed Train-Only & Both (TALE_Clipped, ML_Exact, Log_Decay) using same 9-tau exp_9 inf grid!
        unique_tr_jobs = {}
        for mode in modes_list:
            src_dict = ra_8k[ds]["unmasked_results" if mode == "unmasked" else "masked_results"]
            for kn in ("TALE_Clipped", "ML_Exact", "Log_Decay"):
                c = src_dict[kn]["best_cfg"]
                key = (kn, float(c["tau_train"]), float(c["param"]))
                unique_tr_jobs.setdefault(key, []).append(mode)

        for (kn, tau_tr, param), job_modes in unique_tr_jobs.items():
            need_unm = "unmasked" in job_modes
            w_val_k = eval_temporal_kernel(pre_val["src_dt"], tau_tr, kn, param)
            P_v_np, P_v_g, K_v, Kd_v = fit_tale_gram_safe(pre_val, n_i, reg, beta, w_val_k)
            W_v_np, W_v_g = build_W_dense_fast(P_v_np, P_v_g, Kd_v)
            free_gram(P_v_np, P_v_g, K_v, Kd_v)
            # Val Train-Only score
            (mn_pv, _), (un_pv, _) = eval_with_W_fast(
                W_v_np, W_v_g, X_pos_val, tgt_pos_val, seen_pos_val, n_i, need_unm, seen_batches=seen_b_val
            )
            val_tr_only = {"masked": round(float(np.mean(mn_pv)), 4)}
            if need_unm:
                val_tr_only["unmasked"] = round(float(np.mean(un_pv)), 4)

            best_both_cfg = {}
            best_both_val = {m: -1.0 for m in job_modes}
            for tq in exp_9:
                Xv, tgtv, seenv = build_X_inf_fast(inf_pre_val, n_i, "realtime", tq, kn, param)
                (mn10, _), (un10, _) = eval_with_W_fast(
                    W_v_np, W_v_g, Xv, tgtv, seenv, n_i, need_unm, seen_batches=seen_b_val
                )
                if "masked" in job_modes and float(np.mean(mn10)) > best_both_val["masked"]:
                    sc = float(np.mean(mn10))
                    best_both_val["masked"] = sc
                    best_both_cfg["masked"] = {"tau_train": tau_tr, "tau_q": tq, "param": param, "val_NDCG10": round(sc, 4)}
                if "unmasked" in job_modes and float(np.mean(un10)) > best_both_val["unmasked"]:
                    sc = float(np.mean(un10))
                    best_both_val["unmasked"] = sc
                    best_both_cfg["unmasked"] = {"tau_train": tau_tr, "tau_q": tq, "param": param, "val_NDCG10": round(sc, 4)}
            del W_v_np, W_v_g
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            w_te_k = eval_temporal_kernel(pre_te["src_dt"], tau_tr, kn, param)
            P_t_np, P_t_g, K_t, Kd_t = fit_tale_gram_safe(pre_te, n_i, reg, beta, w_te_k)
            W_t_np, W_t_g = build_W_dense_fast(P_t_np, P_t_g, Kd_t)
            free_gram(P_t_np, P_t_g, K_t, Kd_t)
            (mn10_p, mr10_p), (un10_p, ur10_p) = eval_with_W_fast(
                W_t_np, W_t_g, X_pos_te, tgt_pos_te, seen_pos_te, n_i, need_unm, seen_batches=seen_b_te
            )
            for mode in job_modes:
                n10 = un10_p if mode == "unmasked" else mn10_p
                r10 = ur10_p if mode == "unmasked" else mr10_p
                p01_per_user[mode]["Train-Only"][kn] = n10
                p01_summary[mode]["Train-Only"][kn] = {
                    "NDCG@10": round(float(np.mean(n10)), 4),
                    "Recall@10": round(float(np.mean(r10)), 4),
                    "val_NDCG10": val_tr_only[mode],
                    "cfg": {"tau_train": tau_tr, "tau_inf_pos": tau_inf, "param": param},
                }

                bcfg = best_both_cfg[mode]
                Xt, tgtt, seent = build_X_inf_fast(inf_pre_te, n_i, "realtime", bcfg["tau_q"], kn, param)
                (mn10_b, mr10_b), (un10_b, ur10_b) = eval_with_W_fast(
                    W_t_np, W_t_g, Xt, tgtt, seent, n_i, eval_unmasked=(mode == "unmasked"), seen_batches=seen_b_te
                )
                n10b = un10_b if mode == "unmasked" else mn10_b
                r10b = ur10_b if mode == "unmasked" else mr10_b
                p01_per_user[mode]["Both"][kn] = n10b
                p01_summary[mode]["Both"][kn] = {
                    "NDCG@10": round(float(np.mean(n10b)), 4),
                    "Recall@10": round(float(np.mean(r10b)), 4),
                    "val_NDCG10": bcfg["val_NDCG10"],
                    "cfg": bcfg,
                }
            del W_t_np, W_t_g
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Stats + Validation-selected winning regime per mode & kernel
        p01_modes_out = {}
        for mode in modes_list:
            stats_reg = {}
            for cmp_reg in ("Both", "Inference-Only"):
                raw_t, pvals = {}, {}
                for kn in KERNELS_P01:
                    st = paired_stat_test(p01_per_user[mode][cmp_reg][kn], p01_per_user[mode]["Train-Only"][kn])
                    raw_t[kn] = st
                    pvals[kn] = st["p_wilcoxon"]
                ph = holm_correction(pvals)
                for kn in KERNELS_P01:
                    raw_t[kn]["p_holm"] = ph[kn]
                stats_reg[f"{cmp_reg}_vs_Train-Only"] = raw_t

            # Both vs Inference-Only
            raw_bi, pbi = {}, {}
            for kn in KERNELS_P01:
                st = paired_stat_test(p01_per_user[mode]["Both"][kn], p01_per_user[mode]["Inference-Only"][kn])
                raw_bi[kn] = st
                pbi[kn] = st["p_wilcoxon"]
            phbi = holm_correction(pbi)
            for kn in KERNELS_P01:
                raw_bi[kn]["p_holm"] = phbi[kn]
            stats_reg["Both_vs_Inference-Only"] = raw_bi

            for reg_name in ("Train-Only", "Inference-Only", "Both"):
                raw_t, pvals = {}, {}
                for rv in ("Pure_Exp", "TALE_Clipped", "Log_Decay"):
                    st = paired_stat_test(p01_per_user[mode][reg_name]["ML_Exact"], p01_per_user[mode][reg_name][rv])
                    raw_t[rv] = st
                    pvals[rv] = st["p_wilcoxon"]
                ph = holm_correction(pvals)
                for rv in ("Pure_Exp", "TALE_Clipped", "Log_Decay"):
                    raw_t[rv]["p_holm"] = ph[rv]
                stats_reg[f"ML_vs_rivals_in_{reg_name}"] = raw_t

            val_selected_regime = {}
            for kn in KERNELS_P01:
                best_r = max(("Train-Only", "Inference-Only", "Both"), key=lambda r: p01_summary[mode][r][kn]["val_NDCG10"])
                val_selected_regime[kn] = {
                    "best_regime_by_val": best_r,
                    "val_scores": {r: p01_summary[mode][r][kn]["val_NDCG10"] for r in ("Train-Only", "Inference-Only", "Both")},
                    "test_ndcg10_at_val_selected": p01_summary[mode][best_r][kn]["NDCG@10"],
                }

            p01_modes_out[mode] = {
                "inf_tau_grid": exp_9,
                "summary": p01_summary[mode],
                "stats": stats_reg,
                "validation_selected_regime": val_selected_regime,
            }
            print(f"  [1C {ds} | {mode}]", flush=True)
            for r in ("Train-Only", "Inference-Only", "Both"):
                print(
                    f"    {r:14s}: " + " | ".join(f"{k}:{p01_summary[mode][r][k]['NDCG@10']:.3f}(v{p01_summary[mode][r][k]['val_NDCG10']:.2f})" for k in KERNELS_P01),
                    flush=True,
                )

        results["table9_p01_9tau"][ds] = p01_modes_out

        # ------------------------------------------------------------------
        # 1D-1: Table 11 Stratified Analysis vs 9-tau Pure_Exp (Amazon_Sports, FSQ, Gowalla)
        # ------------------------------------------------------------------
        if ds in ("Amazon_Sports", "Foursquare-TKY", "Gowalla"):
            gaps_d = np.zeros(n_u, dtype=np.float64)
            seq_lens = np.zeros(n_u, dtype=np.int32)
            item_pop = np.zeros(n_i, dtype=np.int32)
            tgt_items = np.zeros(n_u, dtype=np.int32)
            is_rep_tgt = np.zeros(n_u, dtype=np.int32)
            for u, s in enumerate(seqs):
                tr = s[:-1]
                seq_lens[u] = len(tr)
                gaps_d[u] = max(0.0, (s[-1][0] - tr[-1][0]) / 86400.0)
                tgt_items[u] = s[-1][1]
                seen_u = set()
                for _, it in tr:
                    item_pop[it] += 1
                    seen_u.add(it)
                is_rep_tgt[u] = 1 if tgt_items[u] in seen_u else 0
            tgt_pop = item_pop[tgt_items]

            ml_v = uv_prim_kernels["ML_Exact"]
            exp_v = uv_prim_kernels["Pure_Exp_9tau"]
            tl_v = uv_prim_kernels["TALE_Clipped"]

            q_g = np.percentile(gaps_d, [0, 25, 50, 75, 100])
            if q_g[1] == 0.0:
                pos = gaps_d[gaps_d > 0]
                p33, p67 = np.percentile(pos, [33.3, 66.7])
                gap_s = stratify_bins(ml_v, exp_v, tl_v, gaps_d, ["Zero_Gap", "Pos_Short", "Pos_Med", "Pos_Long"], [0.0, 1e-9, p33, p67, gaps_d.max() + 1.0])
            else:
                gap_s = stratify_bins(ml_v, exp_v, tl_v, gaps_d, ["Q1_Short", "Q2_Med", "Q3_Long", "Q4_VeryLong"], [q_g[0], q_g[1], q_g[2], q_g[3], q_g[4] + 1.0])
            qp = np.percentile(tgt_pop, [0, 50, 85, 100])
            pop_s = stratify_bins(ml_v, exp_v, tl_v, tgt_pop, ["Long_Tail_50pct", "Mid_35pct", "Head_15pct"], [qp[0], max(qp[1], qp[0] + 1), max(qp[2], qp[1] + 1), qp[3] + 1])

            ds_t11 = {"mode": prim_mode, "by_time_gap": gap_s, "by_target_popularity": pop_s}
            if prim_unm:
                rep_s = stratify_bins(ml_v, exp_v, tl_v, is_rep_tgt, ["Novel_Target", "Repeat_Target"], [0, 1, 2])
                ds_t11["by_repeat_status"] = rep_s
                # Exact weighted-sum check!
                n_nov, n_rep = rep_s["Novel_Target"]["n_users"], rep_s["Repeat_Target"]["n_users"]
                w_diff = (n_nov * (rep_s["Novel_Target"]["ML_Exact"] - rep_s["Novel_Target"]["Pure_Exp_9tau"])
                          + n_rep * (rep_s["Repeat_Target"]["ML_Exact"] - rep_s["Repeat_Target"]["Pure_Exp_9tau"])) / (n_nov + n_rep)
                tot_diff = float(np.mean(ml_v - exp_v))
                assert abs(w_diff - tot_diff) < 1e-3, f"Table 11 weighted mismatch on {ds}: {w_diff} vs {tot_diff}"
                results["meta_checks"][f"{ds}_table11_weighted_diff"] = round(w_diff, 4)

            results["table11_stratified_vs_exp9"][ds] = ds_t11

        # ------------------------------------------------------------------
        # 1D-2: Table 12 User Heterogeneity vs 9-tau Pure_Exp
        # ------------------------------------------------------------------
        ustats_test = compute_user_temporal_stats(seqs)
        ustats_val = compute_user_temporal_stats(val_seqs)
        q_gap_val = assign_quartiles(ustats_val["med_gap"])
        q_gap_test = assign_quartiles(ustats_test["med_gap"])

        gain_tr = p01_per_user[prim_mode]["Train-Only"]["ML_Exact"] - p01_per_user[prim_mode]["Train-Only"]["Pure_Exp"]
        gain_both = p01_per_user[prim_mode]["Both"]["ML_Exact"] - p01_per_user[prim_mode]["Both"]["Pure_Exp"]

        spearman_res = {}
        for gname, gvec in [("Train-Only", gain_tr), ("Both", gain_both)]:
            spearman_res[gname] = {}
            for feat_name, fvec in [
                ("hill_xi", ustats_test["hill_xi"]),
                ("tail_ratio_log10", ustats_test["tail_ratio"]),
                ("median_gap_log10", np.where(ustats_test["med_gap"] > 0, np.log10(np.maximum(ustats_test["med_gap"], 1e-12)), np.nan)),
                ("hist_len", ustats_test["hist_len"].astype(np.float64)),
            ]:
                mask = ~np.isnan(fvec)
                if int(np.sum(mask)) >= 30 and np.std(fvec[mask]) > 0:
                    spearman_res[gname][feat_name] = bootstrap_spearman(fvec[mask], gvec[mask], n_boot=2000, seed=42)

        ml_taus = [float(x) for x in tau_3]
        ml_alphas = get_param_grid("ML_Exact")
        ml_cfgs = [(t, a) for t in ml_taus for a in ml_alphas]
        val_mat = np.zeros((len(ml_cfgs), len(val_seqs)), dtype=np.float64)
        for ci, (t_c, a_c) in enumerate(ml_cfgs):
            wv = eval_temporal_kernel(pre_val["src_dt"], t_c, "ML_Exact", a_c)
            Pv_np, Pv_g, Kv, Kdv = fit_tale_gram_safe(pre_val, n_i, reg, beta, wv)
            (mn10, _), (un10, _) = eval_with_gram_fast(
                Pv_np, Pv_g, Kv, Kdv, X_pos_val, tgt_pos_val, seen_pos_val, n_i, prim_unm, seen_batches=seen_b_val
            )
            val_mat[ci] = un10 if prim_unm else mn10
            free_gram(Pv_np, Pv_g, Kv, Kdv)

        gap_q_info = []
        chosen_cis = set()
        for qid in range(4):
            vmask = q_gap_val == qid
            means = np.mean(val_mat[:, vmask], axis=1)
            best_ci = int(np.argmax(means))
            chosen_cis.add(best_ci)
            t_b, a_b = ml_cfgs[best_ci]
            gap_q_info.append({
                "quartile": f"Q{qid+1}",
                "n_test_users": int(np.sum(q_gap_test == qid)),
                "best_ci": best_ci,
                "best_tau": t_b,
                "best_alpha": a_b,
            })

        global_best_ci = int(np.argmax(np.mean(val_mat, axis=1)))
        test_mat = {}
        for ci in sorted(chosen_cis | {global_best_ci}):
            t_c, a_c = ml_cfgs[ci]
            wt = eval_temporal_kernel(pre_te["src_dt"], t_c, "ML_Exact", a_c)
            Pt_np, Pt_g, Kt, Kdt = fit_tale_gram_safe(pre_te, n_i, reg, beta, wt)
            (mn10, _), (un10, _) = eval_with_gram_fast(
                Pt_np, Pt_g, Kt, Kdt, X_pos_te, tgt_pos_te, seen_pos_te, n_i, prim_unm, seen_batches=seen_b_te
            )
            test_mat[ci] = un10 if prim_unm else mn10
            free_gram(Pt_np, Pt_g, Kt, Kdt)

        global_vec = test_mat[global_best_ci]
        adapt_vec = np.zeros(n_u, dtype=np.float64)
        for qid, qi in enumerate(gap_q_info):
            tmask = q_gap_test == qid
            ci = qi["best_ci"]
            adapt_vec[tmask] = test_mat[ci][tmask]
            st_q_exp9 = paired_stat_test(p01_per_user[prim_mode]["Train-Only"]["ML_Exact"][tmask],
                                         p01_per_user[prim_mode]["Train-Only"]["Pure_Exp"][tmask])
            st_q_both = paired_stat_test(p01_per_user[prim_mode]["Both"]["ML_Exact"][tmask],
                                         p01_per_user[prim_mode]["Both"]["Pure_Exp"][tmask])
            qi["test_ml_minus_exp9"] = st_q_exp9["abs_diff"]
            qi["test_ml_minus_exp9_ci95"] = st_q_exp9["ci95_abs"]
            qi["both_ml_minus_exp9"] = st_q_both["abs_diff"]
            qi["test_ndcg10_global"] = round(float(np.mean(global_vec[tmask])), 4)
            qi["test_ndcg10_group_opt"] = round(float(np.mean(test_mat[ci][tmask])), 4)

        adapt_stat = paired_stat_test(adapt_vec, global_vec)
        quart_adapt_pvals_raw[ds] = adapt_stat["p_wilcoxon"]

        # Weighted Q1..Q4 check
        w_q_gain = sum(qi["n_test_users"] * qi["test_ml_minus_exp9"] for qi in gap_q_info) / n_u
        results["meta_checks"][f"{ds}_table12_q_weighted_diff"] = round(w_q_gain, 4)

        results["table12_user_het_vs_exp9"][ds] = {
            "primary_mode": prim_mode,
            "global_test_ndcg10": round(float(np.mean(global_vec)), 4),
            "gap_quartile_adaptive_test_ndcg10": round(float(np.mean(adapt_vec)), 4),
            "gap_quartile_adaptive_vs_global": adapt_stat,
            "gap_quartiles": gap_q_info,
            "spearman_vs_exp9": spearman_res,
        }
        print(
            f"  [1D-2 {ds}] Glb={np.mean(global_vec):.2f} vs QAdapt={np.mean(adapt_vec):.2f} (p={adapt_stat['p_wilcoxon']:.4f}) | "
            f"Q1={gap_q_info[0]['test_ml_minus_exp9']:+.2f}, Q4={gap_q_info[3]['test_ml_minus_exp9']:+.2f} | "
            f"rho(med_gap,Tr)={spearman_res['Train-Only'].get('median_gap_log10',{}).get('spearman_rho')}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # 1D-3: Table 13 Foursquare-TKY Ground-Truth Venue Categories (9-tau Pure_Exp + exact p + Holm + 121-to-6 map)
        # ------------------------------------------------------------------
        if ds == "Foursquare-TKY":
            idx2rawcat = load_fsq_item_categories()
            macro_groups = {}
            fine_groups = {}
            all_121_cats = defaultdict(int)
            for u, seq in enumerate(seqs):
                tr = seq[:-1]
                tgt_it = seq[-1][1]
                raw_cat = idx2rawcat.get(tgt_it, "UNKNOWN")
                all_121_cats[raw_cat] += 1
                macro = map_fsq_macro_category(raw_cat)
                seen_ts = [x[0] for x in tr if x[1] == tgt_it]
                is_rep = len(seen_ts) > 0
                revisit_gap = (seq[-1][0] - seen_ts[-1]) / 86400.0 if is_rep else np.nan
                macro_groups.setdefault(macro, []).append((u, is_rep, revisit_gap, raw_cat))
                fine_groups.setdefault(raw_cat, []).append((u, is_rep, revisit_gap))

            ml_u = p01_per_user["unmasked"]["Train-Only"]["ML_Exact"]
            ex_u = p01_per_user["unmasked"]["Train-Only"]["Pure_Exp"]
            ml_b = p01_per_user["unmasked"]["Both"]["ML_Exact"]
            ex_b = p01_per_user["unmasked"]["Both"]["Pure_Exp"]

            item_pop_c = Counter(x[1] for s in seqs for x in s[:-1])
            tgt_pops = np.array([item_pop_c[s[-1][1]] for s in seqs])
            pop_med = float(np.median(tgt_pops))

            macro_summary = {}
            p_macro_tr, p_macro_both = {}, {}
            for macro, rows in sorted(macro_groups.items(), key=lambda kv: -len(kv[1])):
                us = np.array([r[0] for r in rows], dtype=np.int32)
                reps = np.array([r[1] for r in rows], dtype=bool)
                gaps = np.array([r[2] for r in rows], dtype=np.float64)
                valid_gaps = gaps[~np.isnan(gaps)]
                st_tr = paired_stat_test(ml_u[us], ex_u[us])
                st_b = paired_stat_test(ml_b[us], ex_b[us])
                p_macro_tr[macro] = st_tr["p_wilcoxon"]
                p_macro_both[macro] = st_b["p_wilcoxon"]
                macro_summary[macro] = {
                    "n_users": int(len(us)),
                    "repeat_rate_pct": round(float(np.mean(reps)) * 100.0, 2),
                    "longtail_target_pct": round(float(np.mean(tgt_pops[us] <= pop_med)) * 100.0, 2),
                    "median_revisit_gap_days": round(float(np.median(valid_gaps)), 3) if len(valid_gaps) else None,
                    "Pure_Exp9_ndcg10": round(float(np.mean(ex_u[us])), 4),
                    "ML_Exact_ndcg10": round(float(np.mean(ml_u[us])), 4),
                    "ML_minus_Exp9": st_tr,
                    "Both_Pure_Exp9_ndcg10": round(float(np.mean(ex_b[us])), 4),
                    "Both_ML_Exact_ndcg10": round(float(np.mean(ml_b[us])), 4),
                    "Both_ML_minus_Exp9": st_b,
                }
            ph_tr = holm_correction(p_macro_tr)
            ph_b = holm_correction(p_macro_both)
            for mk in macro_summary:
                macro_summary[mk]["ML_minus_Exp9"]["p_holm_6"] = ph_tr[mk]
                macro_summary[mk]["Both_ML_minus_Exp9"]["p_holm_6"] = ph_b[mk]

            # Weighted-sum assertion across all 2,293 test targets
            tot_n = sum(v["n_users"] for v in macro_summary.values())
            w_exp = sum(v["n_users"] * v["Pure_Exp9_ndcg10"] for v in macro_summary.values()) / tot_n
            w_ml = sum(v["n_users"] * v["ML_Exact_ndcg10"] for v in macro_summary.values()) / tot_n
            assert tot_n == 2293
            assert abs(w_exp - 33.8401) < 1e-3, f"Table 13 weighted Pure_Exp={w_exp}"
            assert abs(w_ml - 34.7107) < 1e-3, f"Table 13 weighted ML={w_ml}"
            results["meta_checks"]["fsq_table13_weighted_exp9"] = round(w_exp, 4)
            results["meta_checks"]["fsq_table13_weighted_ml"] = round(w_ml, 4)
            results["meta_checks"]["fsq_table13_weighted_diff"] = round(w_ml - w_exp, 4)

            # Fine-grained exploratory categories (n >= 15) WITH Holm correction
            fine_summary = {}
            p_fine_tr, p_fine_b = {}, {}
            for fcat, rows in sorted(fine_groups.items(), key=lambda kv: -len(kv[1])):
                if len(rows) < 15:
                    continue
                us = np.array([r[0] for r in rows], dtype=np.int32)
                reps = np.array([r[1] for r in rows], dtype=bool)
                st_ex = paired_stat_test(ml_u[us], ex_u[us])
                st_b = paired_stat_test(ml_b[us], ex_b[us])
                p_fine_tr[fcat] = st_ex["p_wilcoxon"]
                p_fine_b[fcat] = st_b["p_wilcoxon"]
                fine_summary[fcat] = {
                    "macro": map_fsq_macro_category(fcat),
                    "n_users": int(len(us)),
                    "repeat_rate_pct": round(float(np.mean(reps)) * 100.0, 2),
                    "longtail_target_pct": round(float(np.mean(tgt_pops[us] <= pop_med)) * 100.0, 2),
                    "Pure_Exp9_ndcg10": round(float(np.mean(ex_u[us])), 3),
                    "ML_Exact_ndcg10": round(float(np.mean(ml_u[us])), 3),
                    "ML_minus_Exp9": st_ex["abs_diff"],
                    "ci95": st_ex["ci95_abs"],
                    "p_wilcoxon": st_ex["p_wilcoxon"],
                    "Both_ML_minus_Exp9": st_b["abs_diff"],
                    "Both_p_wilcoxon": st_b["p_wilcoxon"],
                }
            ph_fine_tr = holm_correction(p_fine_tr)
            ph_fine_b = holm_correction(p_fine_b)
            for fc in fine_summary:
                fine_summary[fc]["p_holm"] = ph_fine_tr[fc]
                fine_summary[fc]["Both_p_holm"] = ph_fine_b[fc]

            # Complete 121-to-6 mapping table for Appendix D!
            macro_to_fine_121 = defaultdict(list)
            for fcat, cnt in sorted(all_121_cats.items(), key=lambda kv: (-kv[1], kv[0])):
                macro_to_fine_121[map_fsq_macro_category(fcat)].append((fcat, int(cnt)))
            print(f"  [1D-3 FSQ Categories] Total={tot_n}, unique fine={len(all_121_cats)}, weighted Pure_Exp9={w_exp:.4f} -> ML={w_ml:.4f} (diff={w_ml-w_exp:+.4f})", flush=True)
            for mk, mv in macro_summary.items():
                print(
                    f"    {mk:26s} n={mv['n_users']:4d} | Exp9={mv['Pure_Exp9_ndcg10']:5.2f} -> ML={mv['ML_Exact_ndcg10']:5.2f} "
                    f"({mv['ML_minus_Exp9']['abs_diff']:+.2f}, p={mv['ML_minus_Exp9']['p_wilcoxon']:.2e}, pH={mv['ML_minus_Exp9']['p_holm_6']:.2e}) | Both={mv['Both_ML_minus_Exp9']['abs_diff']:+.2f}",
                    flush=True,
                )

            results["table13_fsq_categories_vs_exp9"] = {
                "n_test_targets": int(tot_n),
                "n_unique_fine_categories": int(len(all_121_cats)),
                "macro_categories": macro_summary,
                "fine_categories_n15plus": fine_summary,
                "appendix_d_121_to_6_mapping": dict(macro_to_fine_121),
            }

        # ------------------------------------------------------------------
        # 1D-4: Table 14 Beyond-Accuracy Audit vs 9-tau Pure_Exp
        # ------------------------------------------------------------------
        pop_cnt = np.zeros(n_i, dtype=np.float64)
        n_tr_total = 0
        for seq in seqs:
            for _, it in seq[:-1]:
                pop_cnt[it] += 1.0
                n_tr_total += 1
        mask_seen = not prim_unm
        mode_key = "unmasked_results" if prim_unm else "masked_results"
        ds_ba = {"mode": "Unmasked" if prim_unm else "Masked", "models": {}, "stats_ML_vs_Exp9": {}}
        uv_ba = {}

        # Pure_Exp_9tau + TALE_Clipped + Log_Decay + ML_Exact
        cfg_map_ba = {
            "Pure_Exp_9tau": exp9_summary[prim_mode]["best_cfg"],
            "TALE_Clipped": ra_8k[ds][mode_key]["TALE_Clipped"]["best_cfg"],
            "Log_Decay": ra_8k[ds][mode_key]["Log_Decay"]["best_cfg"],
            "ML_Exact": ra_8k[ds][mode_key]["ML_Exact"]["best_cfg"],
        }
        for kname, cfg in cfg_map_ba.items():
            top10, n10 = get_tale_top10_safe(
                seqs, n_i, reg, cfg["tau_train"],
                "Pure_Exp" if kname == "Pure_Exp_9tau" else kname,
                cfg["param"], beta, tau_inf, tc_te, pre_te, mask_seen=mask_seen,
            )
            ba, uvs = compute_beyond_accuracy(top10, pop_cnt, n_tr_total, n_i)
            ba["NDCG@10_check"] = round(n10, 4)
            ds_ba["models"][kname] = ba
            uv_ba[kname] = uvs

        if prim_unm:
            both_cfg = p01_summary["unmasked"]["Both"]["ML_Exact"]["cfg"]
            top10_b, n10_b = get_tale_top10_safe(
                seqs, n_i, reg, both_cfg["tau_train"], "ML_Exact", both_cfg["param"], beta, tau_inf, tc_te, pre_te,
                mask_seen=False, inf_mode="Both", tau_inf_real=both_cfg["tau_q"], alpha_inf_real=both_cfg["param"],
            )
            ba_b, _ = compute_beyond_accuracy(top10_b, pop_cnt, n_tr_total, n_i)
            ba_b["NDCG@10_check"] = round(n10_b, 4)
            ds_ba["models"]["ML_Exact_Both"] = ba_b

            d_actr = v3_p2_p03[ds]["repeat_baselines"]["ACT-R_BLA"]["best_d"]
            top10_a, n10_a = get_actr_top10(seqs, n_i, d_actr=d_actr)
            ba_a, _ = compute_beyond_accuracy(top10_a, pop_cnt, n_tr_total, n_i)
            ba_a["NDCG@10_check"] = round(n10_a, 4)
            ds_ba["models"]["ACT-R_BLA"] = ba_a

            w_hyb = v3_p2_p03[ds]["hybrids"]["TALE_ML_Both+ACTR"]["best_w_actr"]
            A_te = build_actr_log1p_sparse(seqs, n_i, d_actr=d_actr)
            top10_h, n10_h = get_tale_top10_safe(
                seqs, n_i, reg, both_cfg["tau_train"], "ML_Exact", both_cfg["param"], beta, tau_inf, tc_te, pre_te,
                mask_seen=False, inf_mode="Both", tau_inf_real=both_cfg["tau_q"], alpha_inf_real=both_cfg["param"],
                actr_sp=A_te, w_actr=w_hyb,
            )
            ba_h, _ = compute_beyond_accuracy(top10_h, pop_cnt, n_tr_total, n_i)
            ba_h["NDCG@10_check"] = round(n10_h, 4)
            ds_ba["models"]["TALE_Both+ACTR"] = ba_h

        p_raw_ba = {}
        for met in ("LT@10", "ARP@10", "Nov@10"):
            st = paired_stat_test(uv_ba["ML_Exact"][met], uv_ba["Pure_Exp_9tau"][met])
            ds_ba["stats_ML_vs_Exp9"][met] = st
            p_raw_ba[met] = st["p_wilcoxon"]
        ph_ba = holm_correction(p_raw_ba)
        for met in ds_ba["stats_ML_vs_Exp9"]:
            ds_ba["stats_ML_vs_Exp9"][met]["p_holm"] = ph_ba[met]

        results["table14_beyond_accuracy_vs_exp9"][ds] = ds_ba
        print(
            f"  [1D-4 {ds}] Exp9 ARP={ds_ba['models']['Pure_Exp_9tau']['ARP@10']:.2f} -> ML ARP={ds_ba['models']['ML_Exact']['ARP@10']:.2f} "
            f"({ds_ba['stats_ML_vs_Exp9']['ARP@10']['rel_diff_pct']:+.1f}%, pH={ph_ba['ARP@10']:.2e}) | "
            f"LT: {ds_ba['models']['Pure_Exp_9tau']['LT@10_pct']:.2f}% -> {ds_ba['models']['ML_Exact']['LT@10_pct']:.2f}%",
            flush=True,
        )

        # Save incremental checkpoint
        with open(out_path, "w", encoding="utf-8") as fw:
            json.dump(results, fw, indent=2, ensure_ascii=False)
        print(f"  >>> Saved checkpoint ({time.time()-t_ds:.1f}s)", flush=True)

    # Global Holm correction across 7 datasets for quartile-adaptive routing
    ph_q = holm_correction(quart_adapt_pvals_raw)
    for ds in DATASETS:
        results["table12_user_het_vs_exp9"][ds]["gap_quartile_adaptive_vs_global"]["p_holm_7ds"] = ph_q[ds]

    # Fair tau_train x tau_q Both check on Foursquare-TKY & Gowalla (Unmasked):
    # Allows heavy-tailed kernels to also tune tau_train in [0.5, 2.5, 10.0, 50.0] during Both!
    if "table9_mobility_both_fair_tautr" not in results or len(results.get("table9_mobility_both_fair_tautr", {})) < 2:
        fair_both = {}
        for ds in ("Foursquare-TKY", "Gowalla"):
            print(f"\n[Fair Both Check] {ds} (tau_train in [0.5, 2.5, 10.0, 50.0] x exp_9 tau_q)", flush=True)
            seqs, n_u, n_i = load_dataset(ds)
            val_seqs = build_val_sequences(seqs)
            base_cfg = ra_8k[ds]["base_tale_cfg"]
            reg, beta, tau_inf, win_days, tau0 = (
                float(base_cfg["reg_weight"]), float(base_cfg["beta"]), float(base_cfg["tau_inf"]), float(base_cfg["window_days"]), float(base_cfg["tau0"])
            )
            tc_te = compute_causal_trend_counts(seqs, window_days=win_days)
            tc_val = compute_causal_trend_counts(val_seqs, window_days=win_days)
            pre_te = preextract_tale_pairs_with_pos(seqs, 50, tc_te)
            pre_val = preextract_tale_pairs_with_pos(val_seqs, 50, tc_val)
            inf_pre_te = preextract_inf_data(seqs, 50)
            inf_pre_val = preextract_inf_data(val_seqs, 50)
            _, exp_9 = get_tau_grids(ds, tau0, True)
            exp_9 = [float(x) for x in exp_9]
            tr_cands = [0.5, 2.5, 10.0, 50.0]

            bu_fb = 1500 if n_i > 10000 else 3000
            _, _, seen_v_ref = build_X_inf_fast(inf_pre_val, n_i, "positional", tau_inf)
            _, _, seen_t_ref = build_X_inf_fast(inf_pre_te, n_i, "positional", tau_inf)
            seen_bv_fb = prebuild_seen_batches(seen_v_ref, bu_fb)
            seen_bt_fb = prebuild_seen_batches(seen_t_ref, bu_fb)

            ds_fb = {}
            fb_vecs = {}
            for kn in ("TALE_Clipped", "ML_Exact", "Log_Decay"):
                param = float(ra_8k[ds]["unmasked_results"][kn]["best_cfg"]["param"])
                best_v, best_c = -1.0, None
                for tt in tr_cands:
                    wv = eval_temporal_kernel(pre_val["src_dt"], tt, kn, param)
                    Pv_np, Pv_g, Kv, Kdv = fit_tale_gram_safe(pre_val, n_i, reg, beta, wv)
                    Wv_np, Wv_g = build_W_dense_fast(Pv_np, Pv_g, Kdv)
                    free_gram(Pv_np, Pv_g, Kv, Kdv)
                    for tq in exp_9:
                        Xv, tgtv, seenv = build_X_inf_fast(inf_pre_val, n_i, "realtime", tq, kn, param)
                        _, (un10, _) = eval_with_W_fast(
                            Wv_np, Wv_g, Xv, tgtv, seenv, n_i, True, seen_batches=seen_bv_fb
                        )
                        sc = float(np.mean(un10))
                        if sc > best_v:
                            best_v = sc
                            best_c = {"tau_train": tt, "tau_q": tq, "param": param, "val_NDCG10": round(sc, 4)}
                    del Wv_np, Wv_g
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                wt = eval_temporal_kernel(pre_te["src_dt"], best_c["tau_train"], kn, param)
                Pt_np, Pt_g, Kt, Kdt = fit_tale_gram_safe(pre_te, n_i, reg, beta, wt)
                Xt, tgtt, seent = build_X_inf_fast(inf_pre_te, n_i, "realtime", best_c["tau_q"], kn, param)
                _, (un10_t, ur10_t) = eval_with_gram_fast(
                    Pt_np, Pt_g, Kt, Kdt, Xt, tgtt, seent, n_i, True, seen_batches=seen_bt_fb
                )
                free_gram(Pt_np, Pt_g, Kt, Kdt)
                ds_fb[kn] = {
                    "NDCG@10": round(float(np.mean(un10_t)), 4),
                    "Recall@10": round(float(np.mean(ur10_t)), 4),
                    "cfg": best_c,
                }
                fb_vecs[kn] = un10_t
                print(f"  {kn:13s}: N@10={ds_fb[kn]['NDCG@10']:.4f} R@10={ds_fb[kn]['Recall@10']:.4f} cfg={best_c}", flush=True)

            # Recompute Pure_Exp Both test vector on test to run paired Wilcoxon vs fair-tuned ML/Log/Clip
            pe_cfg = results["table9_p01_9tau"][ds]["unmasked"]["summary"]["Both"]["Pure_Exp"]["cfg"]
            wt_pe = eval_temporal_kernel(pre_te["src_dt"], pe_cfg["tau_train"], "Pure_Exp", None)
            P_pe_np, P_pe_g, K_pe, Kd_pe = fit_tale_gram_safe(pre_te, n_i, reg, beta, wt_pe)
            Xt_pe, tgtt, seent = build_X_inf_fast(inf_pre_te, n_i, "realtime", pe_cfg["tau_q"], "Pure_Exp", None)
            _, (un10_pe, _) = eval_with_gram_fast(
                P_pe_np, P_pe_g, K_pe, Kd_pe, Xt_pe, tgtt, seent, n_i, True, seen_batches=seen_bt_fb
            )
            free_gram(P_pe_np, P_pe_g, K_pe, Kd_pe)
            stats_vs_pe = {kn: paired_stat_test(fb_vecs[kn], un10_pe) for kn in ("TALE_Clipped", "ML_Exact", "Log_Decay")}
            ph_fb = holm_correction({k: v["p_wilcoxon"] for k, v in stats_vs_pe.items()})
            for k in stats_vs_pe:
                stats_vs_pe[k]["p_holm"] = ph_fb[k]
            ds_fb["Pure_Exp"] = results["table9_p01_9tau"][ds]["unmasked"]["summary"]["Both"]["Pure_Exp"]
            ds_fb["stats_vs_Pure_Exp"] = stats_vs_pe
            fair_both[ds] = ds_fb
        results["table9_mobility_both_fair_tautr"] = fair_both

    with open(out_path, "w", encoding="utf-8") as fw:
        json.dump(results, fw, indent=2, ensure_ascii=False)

    print(f"\nALL V4 STAGE 1 COMPLETE in {time.time()-t0_all:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    run_all()
