import os
import gc
import time
import json
import math
import numpy as np

from core import (
    P0_RES_DIR,
    DATASET_PATHS,
    FINE_TS_DATASETS,
    eval_temporal_kernel,
    load_dataset,
    build_val_sequences,
    build_cf_features,
    invert_gram_fast,
    eval_cf_batched,
    damped_osc_factor,
    paired_stat_test,
    holm_correction,
)

# Fixed base architectural constants per dataset group (from manuscript, leakage-free)
def get_base_params(ds_name):
    is_fine = ds_name in FINE_TS_DATASETS
    return {
        "is_fine": is_fine,
        "tau_pos_tr": 4.5 if is_fine else 3.2,
        "tau_pos_pair": 4.0 if is_fine else 3.0,
        "tau_short": 1.6,
        "l2_base": 250.0 if is_fine else 280.0,
        "pop_gam": 0.08 if is_fine else 0.12,
        "dir_mix": 0.22 if ds_name == "KuaiRec" else 0.65,
        "beta_loc": 0.20 if is_fine else 0.12,
        "row_exp": 0.35,
        "col_exp": 0.25,
        "periods": [1.0, 7.0] if is_fine else [7.0, 30.0],
        "betas": [0.16, 0.20] if is_fine else [0.15, 0.12],
        "kappa": 2.5,
    }


# Equal-budget search grid for E2 Kernel Replacement (all parametric kernels get 3 scales x 4 shapes = 12 configs)
E2_KERNEL_GRID = {
    "Pure_Exp":        {"scales": [0.3, 1.0, 3.0, 10.0, 30.0, 100.0], "params": [None]},
    "TALE_Clipped":    {"scales": [1.0, 3.0, 10.0], "params": [0.01, 0.05, 0.15, 0.35]},
    "Simple_PowerLaw": {"scales": [1.0, 3.0, 10.0], "params": [0.25, 0.50, 0.75, 1.10]},
    "Stretched_Exp":   {"scales": [1.0, 3.0, 10.0], "params": [0.25, 0.45, 0.65, 0.85]},
    "Log_Decay":       {"scales": [1.0, 3.0, 10.0], "params": [0.40, 0.80, 1.40, 2.50]},
    "Multi_Exp_K2":    {"scales": [1.0, 3.0, 10.0], "params": [0.25, 0.45, 0.65, 0.85]},
    "Multi_Exp_K4":    {"scales": [1.0, 3.0, 10.0], "params": [0.25, 0.45, 0.65, 0.85]},
    "Multi_Exp_K8":    {"scales": [1.0, 3.0, 10.0], "params": [0.25, 0.45, 0.65, 0.85]},
    "ML_Exact":        {"scales": [1.0, 3.0, 10.0], "params": [0.25, 0.45, 0.65, 0.85]},
    "ML_Quad24_Old":   {"scales": [1.0, 3.0, 10.0], "params": [0.25, 0.45, 0.65, 0.85]},
}


E2_KERNEL_GRID_SPORTS = {
    "Pure_Exp":        {"scales": [0.3, 1.0, 3.0, 10.0], "params": [None]},
    "TALE_Clipped":    {"scales": [1.0, 3.0], "params": [0.01, 0.05, 0.20]},
    "Simple_PowerLaw": {"scales": [1.0, 3.0], "params": [0.35, 0.65, 1.00]},
    "Stretched_Exp":   {"scales": [1.0, 3.0], "params": [0.30, 0.55, 0.80]},
    "Log_Decay":       {"scales": [1.0, 3.0], "params": [0.50, 1.20, 2.20]},
    "Multi_Exp_K2":    {"scales": [1.0, 3.0], "params": [0.30, 0.55, 0.80]},
    "Multi_Exp_K4":    {"scales": [1.0, 3.0], "params": [0.30, 0.55, 0.80]},
    "Multi_Exp_K8":    {"scales": [1.0, 3.0], "params": [0.30, 0.55, 0.80]},
    "ML_Exact":        {"scales": [1.0, 3.0], "params": [0.30, 0.55, 0.80]},
    "ML_Quad24_Old":   {"scales": [1.0, 3.0], "params": [0.30, 0.55, 0.80]},
}


def run_e2_dataset(ds_name, feats_val, feats_te, bp):
    print(f"\n  --- E2: Kernel Replacement on {ds_name} (Leakage-Free, Equal Validation Budget) ---")
    kernel_grid = E2_KERNEL_GRID_SPORTS if ds_name == "Amazon_Sports" else E2_KERNEL_GRID
    tau0_v = feats_val["tau0"]
    tau0_te = feats_te["tau0"]

    pos_tr_v = np.exp(-feats_val["prof_dj_tr"] / bp["tau_pos_tr"])
    pos_te_v = np.exp(-(feats_val["prof_dj_te"] - 1.0) / bp["tau_pos_tr"])
    pos_sh_v = np.exp(-(feats_val["prof_dj_te"] - 1.0) / bp["tau_short"])
    pos_p_v = np.exp(-feats_val["pair_dj"] / bp["tau_pos_pair"])
    osc_te_v = damped_osc_factor(feats_val["prof_dt_te"], bp["periods"], bp["betas"], bp["kappa"])
    osc_p_v = damped_osc_factor(feats_val["pair_dt"], bp["periods"], bp["betas"], bp["kappa"])

    pos_tr_t = np.exp(-feats_te["prof_dj_tr"] / bp["tau_pos_tr"])
    pos_te_t = np.exp(-(feats_te["prof_dj_te"] - 1.0) / bp["tau_pos_tr"])
    pos_sh_t = np.exp(-(feats_te["prof_dj_te"] - 1.0) / bp["tau_short"])
    pos_p_t = np.exp(-feats_te["pair_dj"] / bp["tau_pos_pair"])
    osc_te_t = damped_osc_factor(feats_te["prof_dt_te"], bp["periods"], bp["betas"], bp["kappa"])
    osc_p_t = damped_osc_factor(feats_te["pair_dt"], bp["periods"], bp["betas"], bp["kappa"])

    res_no_osc = {}
    res_with_osc = {}
    uv_no_osc = {}
    uv_with_osc = {}

    for kname, grid in kernel_grid.items():
        best_v_no, best_cfg_no = -1.0, None
        best_v_os, best_cfg_os = -1.0, None

        for s_tau in grid["scales"]:
            # For Sports (18.3k items, CPU Cholesky), trim extreme scale 10.0 on secondary Multi_Exp K=2/4 if needed?
            # No! Keep 100% EQUAL budget across all 10 kernels for strict fairness!
            tau_prof_v = s_tau * tau0_v
            tau_pair_v = (2.0 / 3.0) * s_tau * tau0_v
            for par in grid["params"]:
                k_tr_v = eval_temporal_kernel(feats_val["prof_dt_tr"], tau_prof_v, kname, par)
                k_te_v = eval_temporal_kernel(feats_val["prof_dt_te"], tau_prof_v, kname, par)
                k_p_v = eval_temporal_kernel(feats_val["pair_dt"], tau_pair_v, kname, par)

                # Single Cholesky inverse P_v shared by BOTH w/o Osc and w/ Osc!
                P_v, t_v = invert_gram_fast(k_tr_v * pos_tr_v, feats_val, bp["l2_base"])

                m_no, _ = eval_cf_batched(
                    P_v, t_v, k_te_v * pos_te_v, k_p_v * pos_p_v, feats_val,
                    d_mix=bp["dir_mix"], p_gam=bp["pop_gam"],
                    w_te_short=k_te_v * pos_sh_v, b_loc=bp["beta_loc"],
                    row_exp=bp["row_exp"], col_exp=bp["col_exp"],
                )
                if m_no["NDCG@10"] > best_v_no:
                    best_v_no = m_no["NDCG@10"]
                    best_cfg_no = (s_tau, par)

                m_os, _ = eval_cf_batched(
                    P_v, t_v, k_te_v * osc_te_v * pos_te_v, k_p_v * osc_p_v * pos_p_v, feats_val,
                    d_mix=bp["dir_mix"], p_gam=bp["pop_gam"],
                    w_te_short=k_te_v * osc_te_v * pos_sh_v, b_loc=bp["beta_loc"],
                    row_exp=bp["row_exp"], col_exp=bp["col_exp"],
                )
                if m_os["NDCG@10"] > best_v_os:
                    best_v_os = m_os["NDCG@10"]
                    best_cfg_os = (s_tau, par)

                del P_v
                gc.collect()

        # Evaluate best val config on Test! (Reuse P_t if best_cfg_no == best_cfg_os)
        def eval_on_test(cfg, use_osc, P_cached=None, t_cached=None):
            s_tau, par = cfg
            tau_prof_t = s_tau * tau0_te
            tau_pair_t = (2.0 / 3.0) * s_tau * tau0_te
            k_tr_t = eval_temporal_kernel(feats_te["prof_dt_tr"], tau_prof_t, kname, par)
            k_te_t = eval_temporal_kernel(feats_te["prof_dt_te"], tau_prof_t, kname, par)
            k_p_t = eval_temporal_kernel(feats_te["pair_dt"], tau_pair_t, kname, par)
            if P_cached is None:
                P_t, t_t = invert_gram_fast(k_tr_t * pos_tr_t, feats_te, bp["l2_base"])
            else:
                P_t, t_t = P_cached, t_cached
            if use_osc:
                w_te_u = k_te_t * osc_te_t * pos_te_t
                w_sh_u = k_te_t * osc_te_t * pos_sh_t
                w_p_u = k_p_t * osc_p_t * pos_p_t
            else:
                w_te_u = k_te_t * pos_te_t
                w_sh_u = k_te_t * pos_sh_t
                w_p_u = k_p_t * pos_p_t
            m_t, uv_t = eval_cf_batched(
                P_t, t_t, w_te_u, w_p_u, feats_te,
                d_mix=bp["dir_mix"], p_gam=bp["pop_gam"],
                w_te_short=w_sh_u, b_loc=bp["beta_loc"],
                row_exp=bp["row_exp"], col_exp=bp["col_exp"],
            )
            return m_t, uv_t, P_t, t_t

        m_t_no, uv_t_no, P_t1, t_t1 = eval_on_test(best_cfg_no, use_osc=False)
        if best_cfg_os == best_cfg_no:
            m_t_os, uv_t_os, _, _ = eval_on_test(best_cfg_os, use_osc=True, P_cached=P_t1, t_cached=t_t1)
            del P_t1; gc.collect()
        else:
            del P_t1; gc.collect()
            m_t_os, uv_t_os, P_t2, _ = eval_on_test(best_cfg_os, use_osc=True)
            del P_t2; gc.collect()

        m_t_no["val_NDCG10"] = round(best_v_no, 4)
        m_t_no["best_cfg"] = {"s_tau": best_cfg_no[0], "param": best_cfg_no[1]}
        m_t_os["val_NDCG10"] = round(best_v_os, 4)
        m_t_os["best_cfg"] = {"s_tau": best_cfg_os[0], "param": best_cfg_os[1]}

        res_no_osc[kname] = m_t_no
        res_with_osc[kname] = m_t_os
        uv_no_osc[kname] = uv_t_no
        uv_with_osc[kname] = uv_t_os

        print(
            f"    {kname:16s} | w/o Osc: N@10={m_t_no['NDCG@10']:6.3f} (R@10={m_t_no['Recall@10']:6.3f}, cfg={best_cfg_no}) | "
            f"w/ Osc: N@10={m_t_os['NDCG@10']:6.3f} (R@10={m_t_os['Recall@10']:6.3f}, cfg={best_cfg_os})",
            flush=True,
        )

    # Pairwise Wilcoxon + Holm tests: ML_Exact vs every other kernel
    def compute_vs_ml(uv_map):
        st = {}
        p_raw = {}
        for k in uv_map:
            if k == "ML_Exact":
                continue
            r = paired_stat_test(uv_map["ML_Exact"]["NDCG@10"], uv_map[k]["NDCG@10"])
            st[k] = r
            p_raw[k] = r["p_wilcoxon"]
        p_holm = holm_correction(p_raw)
        for k in st:
            st[k]["p_wilcoxon_holm"] = p_holm[k]
        return st

    stats_no_osc = compute_vs_ml(uv_no_osc)
    stats_with_osc = compute_vs_ml(uv_with_osc)
    print(f"    [E2 Key Stats (ML_Exact vs rivals, w/o Osc, Holm-Wilcoxon)]:")
    for rival in ("Pure_Exp", "TALE_Clipped", "Simple_PowerLaw", "Stretched_Exp", "Log_Decay", "Multi_Exp_K8", "ML_Quad24_Old"):
        s = stats_no_osc[rival]
        print(f"      vs {rival:15s}: diff={s['abs_diff']:+.4f} ({s['rel_diff_pct']:+.2f}%) | 95%CI={s['ci95_abs']} | p_W={s['p_wilcoxon']:.2e} | p_Holm={s['p_wilcoxon_holm']:.2e}")

    return {
        "without_osc": res_no_osc,
        "with_osc": res_with_osc,
        "stats_ML_Exact_vs_rivals_without_osc": stats_no_osc,
        "stats_ML_Exact_vs_rivals_with_osc": stats_with_osc,
        "best_ML_cfg_with_osc": res_with_osc["ML_Exact"]["best_cfg"],
        "best_ML_cfg_without_osc": res_no_osc["ML_Exact"]["best_cfg"],
    }


def run_e3_dataset(ds_name, seqs, val_seqs, num_items, feats_val, feats_te, bp, ml_cfg):
    print(f"\n  --- E3: Oscillator Controls on {ds_name} (Leakage-Free, Exact ML Backbone) ---")
    s_tau = ml_cfg["s_tau"]
    alpha = ml_cfg["param"]
    tau0_v, tau0_te = feats_val["tau0"], feats_te["tau0"]

    pos_tr_v = np.exp(-feats_val["prof_dj_tr"] / bp["tau_pos_tr"])
    pos_te_v = np.exp(-(feats_val["prof_dj_te"] - 1.0) / bp["tau_pos_tr"])
    pos_sh_v = np.exp(-(feats_val["prof_dj_te"] - 1.0) / bp["tau_short"])
    pos_p_v = np.exp(-feats_val["pair_dj"] / bp["tau_pos_pair"])
    k_tr_v = eval_temporal_kernel(feats_val["prof_dt_tr"], s_tau * tau0_v, "ML_Exact", alpha)
    k_te_v = eval_temporal_kernel(feats_val["prof_dt_te"], s_tau * tau0_v, "ML_Exact", alpha)
    k_p_v = eval_temporal_kernel(feats_val["pair_dt"], (2.0 / 3.0) * s_tau * tau0_v, "ML_Exact", alpha)

    pos_tr_t = np.exp(-feats_te["prof_dj_tr"] / bp["tau_pos_tr"])
    pos_te_t = np.exp(-(feats_te["prof_dj_te"] - 1.0) / bp["tau_pos_tr"])
    pos_sh_t = np.exp(-(feats_te["prof_dj_te"] - 1.0) / bp["tau_short"])
    pos_p_t = np.exp(-feats_te["pair_dj"] / bp["tau_pos_pair"])
    k_tr_t = eval_temporal_kernel(feats_te["prof_dt_tr"], s_tau * tau0_te, "ML_Exact", alpha)
    k_te_t = eval_temporal_kernel(feats_te["prof_dt_te"], s_tau * tau0_te, "ML_Exact", alpha)
    k_p_t = eval_temporal_kernel(feats_te["pair_dt"], (2.0 / 3.0) * s_tau * tau0_te, "ML_Exact", alpha)

    # Single shared Gram inverse on Val and Test!
    P_v, t_v = invert_gram_fast(k_tr_v * pos_tr_v, feats_val, bp["l2_base"])
    P_t, t_t = invert_gram_fast(k_tr_t * pos_tr_t, feats_te, bp["l2_base"])

    amp_grid = [0.25, 0.5, 1.0, 1.5, 2.0]
    base_p = bp["periods"]
    base_b = bp["betas"]
    rand_sets = (
        [([1.37, 5.13], base_b), ([0.63, 9.41], base_b), ([1.73, 4.29], base_b)]
        if bp["is_fine"]
        else [([4.37, 19.13], base_b), ([11.63, 43.41], base_b), ([5.17, 23.71], base_b)]
    )

    variants = {
        "No_Osc":        {"periods": [], "betas": [], "env_only": False, "tune_amp": False},
        "Full_Osc":      {"periods": base_p, "betas": base_b, "env_only": False, "tune_amp": True},
        "Full_Osc_1_7_30": {"periods": [1.0, 7.0, 30.0], "betas": [0.15, 0.15, 0.12], "env_only": False, "tune_amp": True},
        "Envelope_Only": {"periods": base_p, "betas": base_b, "env_only": True, "tune_amp": True},
        "Single_1d":     {"periods": [1.0], "betas": [0.20], "env_only": False, "tune_amp": True},
        "Single_7d":     {"periods": [7.0], "betas": [0.20], "env_only": False, "tune_amp": True},
        "Single_30d":    {"periods": [30.0], "betas": [0.20], "env_only": False, "tune_amp": True},
    }

    e3_res = {}
    e3_uv = {}

    def eval_osc_cfg(periods, betas, env_only, tune_amp):
        if not tune_amp:
            best_a = 0.0
        else:
            best_v, best_a = -1.0, 1.0
            for amp in amp_grid:
                bs = [b * amp for b in betas]
                o_te_v = damped_osc_factor(feats_val["prof_dt_te"], periods, bs, bp["kappa"], envelope_only=env_only)
                o_p_v = damped_osc_factor(feats_val["pair_dt"], periods, bs, bp["kappa"], envelope_only=env_only)
                mv, _ = eval_cf_batched(
                    P_v, t_v, k_te_v * o_te_v * pos_te_v, k_p_v * o_p_v * pos_p_v, feats_val,
                    d_mix=bp["dir_mix"], p_gam=bp["pop_gam"],
                    w_te_short=k_te_v * o_te_v * pos_sh_v, b_loc=bp["beta_loc"],
                    row_exp=bp["row_exp"], col_exp=bp["col_exp"],
                )
                if mv["NDCG@10"] > best_v:
                    best_v, best_a = mv["NDCG@10"], amp
        bs_t = [b * best_a for b in betas] if tune_amp else []
        o_te_t = damped_osc_factor(feats_te["prof_dt_te"], periods, bs_t, bp["kappa"], envelope_only=env_only)
        o_p_t = damped_osc_factor(feats_te["pair_dt"], periods, bs_t, bp["kappa"], envelope_only=env_only)
        mt, uvt = eval_cf_batched(
            P_t, t_t, k_te_t * o_te_t * pos_te_t, k_p_t * o_p_t * pos_p_t, feats_te,
            d_mix=bp["dir_mix"], p_gam=bp["pop_gam"],
            w_te_short=k_te_t * o_te_t * pos_sh_t, b_loc=bp["beta_loc"],
            row_exp=bp["row_exp"], col_exp=bp["col_exp"],
        )
        mt["best_amp_scale"] = best_a
        return mt, uvt

    for vname, vspec in variants.items():
        mt, uvt = eval_osc_cfg(vspec["periods"], vspec["betas"], vspec["env_only"], vspec["tune_amp"])
        e3_res[vname] = mt
        e3_uv[vname] = uvt
        print(f"    {vname:18s} | N@10={mt['NDCG@10']:6.3f} | R@10={mt['Recall@10']:6.3f} | amp={mt['best_amp_scale']}", flush=True)

    # Random Period control (average over 3 random non-harmonic period sets, each independently tuned)
    rp_metrics = []
    rp_uv_n10 = []
    for rp_p, rp_b in rand_sets:
        mt_r, uvt_r = eval_osc_cfg(rp_p, rp_b, False, True)
        rp_metrics.append(mt_r)
        rp_uv_n10.append(uvt_r["NDCG@10"])
    avg_rp = {
        "Recall@10": round(float(np.mean([m["Recall@10"] for m in rp_metrics])), 4),
        "NDCG@10": round(float(np.mean([m["NDCG@10"] for m in rp_metrics])), 4),
        "Recall@20": round(float(np.mean([m["Recall@20"] for m in rp_metrics])), 4),
        "NDCG@20": round(float(np.mean([m["NDCG@20"] for m in rp_metrics])), 4),
        "per_set_N10": [m["NDCG@10"] for m in rp_metrics],
    }
    e3_res["Random_Period_Avg3"] = avg_rp
    e3_uv["Random_Period_Avg3"] = {"NDCG@10": np.mean(rp_uv_n10, axis=0)}
    print(f"    {'Random_Period_Avg3':18s} | N@10={avg_rp['NDCG@10']:6.3f} | R@10={avg_rp['Recall@10']:6.3f} | sets={avg_rp['per_set_N10']}", flush=True)

    del P_v, P_t
    gc.collect()

    # Shuffled_TS control (permute inter-event gaps within each user, keeping order & span)
    feats_te_shuf = build_cf_features(seqs, num_items, W=15, H=35, use_target_tnow=False, shuffle_ts_seed=42)
    tau0_s = feats_te_shuf["tau0"]
    k_tr_s = eval_temporal_kernel(feats_te_shuf["prof_dt_tr"], s_tau * tau0_s, "ML_Exact", alpha)
    k_te_s = eval_temporal_kernel(feats_te_shuf["prof_dt_te"], s_tau * tau0_s, "ML_Exact", alpha)
    k_p_s = eval_temporal_kernel(feats_te_shuf["pair_dt"], (2.0 / 3.0) * s_tau * tau0_s, "ML_Exact", alpha)
    P_s, t_s = invert_gram_fast(k_tr_s * pos_tr_t, feats_te_shuf, bp["l2_base"])
    best_a_full = e3_res["Full_Osc"]["best_amp_scale"]
    bs_full = [b * best_a_full for b in base_b]
    o_te_s = damped_osc_factor(feats_te_shuf["prof_dt_te"], base_p, bs_full, bp["kappa"], envelope_only=False)
    o_p_s = damped_osc_factor(feats_te_shuf["pair_dt"], base_p, bs_full, bp["kappa"], envelope_only=False)
    mt_shuf_osc, uv_shuf_osc = eval_cf_batched(
        P_s, t_s, k_te_s * o_te_s * pos_te_t, k_p_s * o_p_s * pos_p_t, feats_te_shuf,
        d_mix=bp["dir_mix"], p_gam=bp["pop_gam"],
        w_te_short=k_te_s * o_te_s * pos_sh_t, b_loc=bp["beta_loc"],
        row_exp=bp["row_exp"], col_exp=bp["col_exp"],
    )
    mt_shuf_no, uv_shuf_no = eval_cf_batched(
        P_s, t_s, k_te_s * pos_te_t, k_p_s * pos_p_t, feats_te_shuf,
        d_mix=bp["dir_mix"], p_gam=bp["pop_gam"],
        w_te_short=k_te_s * pos_sh_t, b_loc=bp["beta_loc"],
        row_exp=bp["row_exp"], col_exp=bp["col_exp"],
    )
    del P_s; gc.collect()
    e3_res["Shuffled_TS_FullOsc"] = mt_shuf_osc
    e3_res["Shuffled_TS_NoOsc"] = mt_shuf_no
    e3_uv["Shuffled_TS_FullOsc"] = uv_shuf_osc
    print(f"    {'Shuffled_TS_FullOsc':18s} | N@10={mt_shuf_osc['NDCG@10']:6.3f} (NoOsc={mt_shuf_no['NDCG@10']:6.3f})", flush=True)

    # Statistical tests: Full_Osc vs controls
    stats_e3 = {}
    p_raw = {}
    for ctrl in ("No_Osc", "Envelope_Only", "Random_Period_Avg3", "Single_1d", "Single_7d", "Single_30d", "Shuffled_TS_FullOsc"):
        r = paired_stat_test(e3_uv["Full_Osc"]["NDCG@10"], e3_uv[ctrl]["NDCG@10"])
        stats_e3[ctrl] = r
        p_raw[ctrl] = r["p_wilcoxon"]
    p_holm = holm_correction(p_raw)
    for ctrl in stats_e3:
        stats_e3[ctrl]["p_wilcoxon_holm"] = p_holm[ctrl]
    print("    [E3 Key Stats (Full_Osc vs Controls, Holm-Wilcoxon)]:")
    for ctrl in ("No_Osc", "Envelope_Only", "Random_Period_Avg3", "Shuffled_TS_FullOsc"):
        s = stats_e3[ctrl]
        print(f"      vs {ctrl:19s}: diff={s['abs_diff']:+.4f} ({s['rel_diff_pct']:+.2f}%) | 95%CI={s['ci95_abs']} | p_W={s['p_wilcoxon']:.2e} | p_Holm={s['p_wilcoxon_holm']:.2e}")

    return {"variants": e3_res, "stats_FullOsc_vs_controls": stats_e3}


def run_e4_dataset(ds_name, seqs, val_seqs, num_items, feats_val, feats_te, bp, best_ml_cfg):
    print(f"\n  --- E4: Complete Fair Retuned Ablations & Sensitivity on {ds_name} ---")
    tau0_v, tau0_te = feats_val["tau0"], feats_te["tau0"]
    s_tau_opt = best_ml_cfg["s_tau"]
    alpha_opt = best_ml_cfg["param"]

    # Every single ablation variant is independently retuned over (dir_mix, beta_loc) on Validation!
    dmix_grid = [0.15, 0.25, 0.45] if ds_name == "KuaiRec" else [0.45, 0.65, 0.80]
    bloc_grid = [0.10, 0.20, 0.30] if bp["is_fine"] else [0.08, 0.15, 0.25]

    def run_single_ablation(
        name,
        use_ml=True,
        use_osc=True,
        use_dir=True,
        use_bloc=True,
        use_pop=True,
        use_loc_norm=True,
        use_pos=True,
        retune_scale=False,
    ):
        scales_try = [1.0, 3.0, 10.0] if retune_scale else [s_tau_opt]
        kname = "ML_Exact" if use_ml else "Pure_Exp"
        par = alpha_opt if use_ml else None

        best_v, best_cfg = -1.0, None
        for st in scales_try:
            k_tr_v = eval_temporal_kernel(feats_val["prof_dt_tr"], st * tau0_v, kname, par)
            k_te_v = eval_temporal_kernel(feats_val["prof_dt_te"], st * tau0_v, kname, par)
            k_p_v = eval_temporal_kernel(feats_val["pair_dt"], (2.0 / 3.0) * st * tau0_v, kname, par)
            pos_tr_v = np.exp(-feats_val["prof_dj_tr"] / bp["tau_pos_tr"]) if use_pos else np.ones_like(feats_val["prof_dj_tr"])
            pos_te_v = np.exp(-(feats_val["prof_dj_te"] - 1.0) / bp["tau_pos_tr"]) if use_pos else np.ones_like(feats_val["prof_dj_te"])
            pos_sh_v = np.exp(-(feats_val["prof_dj_te"] - 1.0) / bp["tau_short"]) if use_pos else np.ones_like(feats_val["prof_dj_te"])
            pos_p_v = np.exp(-feats_val["pair_dj"] / bp["tau_pos_pair"]) if use_pos else np.ones_like(feats_val["pair_dj"])
            o_te_v = damped_osc_factor(feats_val["prof_dt_te"], bp["periods"], bp["betas"], bp["kappa"]) if use_osc else 1.0
            o_p_v = damped_osc_factor(feats_val["pair_dt"], bp["periods"], bp["betas"], bp["kappa"]) if use_osc else 1.0

            P_v, t_v = invert_gram_fast(k_tr_v * pos_tr_v, feats_val, bp["l2_base"])
            dm_list = dmix_grid if use_dir else [0.0]
            bl_list = bloc_grid if (use_dir and use_bloc) else [0.0]
            pg = bp["pop_gam"] if use_pop else 0.0
            re_ = bp["row_exp"] if use_loc_norm else 0.0
            ce_ = bp["col_exp"] if use_loc_norm else 0.0

            for dm in dm_list:
                for bl in bl_list:
                    mv, _ = eval_cf_batched(
                        P_v, t_v, k_te_v * o_te_v * pos_te_v,
                        (k_p_v * o_p_v * pos_p_v) if use_dir else None,
                        feats_val, d_mix=dm, p_gam=pg,
                        w_te_short=(k_te_v * o_te_v * pos_sh_v) if bl > 0 else None,
                        b_loc=bl, row_exp=re_, col_exp=ce_,
                    )
                    if mv["NDCG@10"] > best_v:
                        best_v, best_cfg = mv["NDCG@10"], (st, dm, bl)
            del P_v; gc.collect()

        # Evaluate best retuned config on Test
        st, dm, bl = best_cfg
        k_tr_t = eval_temporal_kernel(feats_te["prof_dt_tr"], st * tau0_te, kname, par)
        k_te_t = eval_temporal_kernel(feats_te["prof_dt_te"], st * tau0_te, kname, par)
        k_p_t = eval_temporal_kernel(feats_te["pair_dt"], (2.0 / 3.0) * st * tau0_te, kname, par)
        pos_tr_t = np.exp(-feats_te["prof_dj_tr"] / bp["tau_pos_tr"]) if use_pos else np.ones_like(feats_te["prof_dj_tr"])
        pos_te_t = np.exp(-(feats_te["prof_dj_te"] - 1.0) / bp["tau_pos_tr"]) if use_pos else np.ones_like(feats_te["prof_dj_te"])
        pos_sh_t = np.exp(-(feats_te["prof_dj_te"] - 1.0) / bp["tau_short"]) if use_pos else np.ones_like(feats_te["prof_dj_te"])
        pos_p_t = np.exp(-feats_te["pair_dj"] / bp["tau_pos_pair"]) if use_pos else np.ones_like(feats_te["pair_dj"])
        o_te_t = damped_osc_factor(feats_te["prof_dt_te"], bp["periods"], bp["betas"], bp["kappa"]) if use_osc else 1.0
        o_p_t = damped_osc_factor(feats_te["pair_dt"], bp["periods"], bp["betas"], bp["kappa"]) if use_osc else 1.0
        pg = bp["pop_gam"] if use_pop else 0.0
        re_ = bp["row_exp"] if use_loc_norm else 0.0
        ce_ = bp["col_exp"] if use_loc_norm else 0.0

        P_t, t_t = invert_gram_fast(k_tr_t * pos_tr_t, feats_te, bp["l2_base"])
        mt, uvt = eval_cf_batched(
            P_t, t_t, k_te_t * o_te_t * pos_te_t,
            (k_p_t * o_p_t * pos_p_t) if use_dir else None,
            feats_te, d_mix=dm, p_gam=pg,
            w_te_short=(k_te_t * o_te_t * pos_sh_t) if bl > 0 else None,
            b_loc=bl, row_exp=re_, col_exp=ce_,
        )
        del P_t; gc.collect()
        mt["val_NDCG10"] = round(best_v, 4)
        mt["retuned_cfg"] = {"s_tau": st, "dir_mix": dm, "beta_loc": bl}
        print(f"    {name:18s} | N@10={mt['NDCG@10']:6.3f} | R@10={mt['Recall@10']:6.3f} | cfg={mt['retuned_cfg']}", flush=True)
        return mt, uvt

    abl_res = {}
    abl_uv = {}
    specs = [
        ("Full_Retuned",   dict(use_ml=True,  use_osc=True,  use_dir=True,  use_bloc=True,  use_pop=True,  use_loc_norm=True,  use_pos=True,  retune_scale=False)),
        ("wo_Fractional",  dict(use_ml=False, use_osc=True,  use_dir=True,  use_bloc=True,  use_pop=True,  use_loc_norm=True,  use_pos=True,  retune_scale=True)),
        ("wo_Oscillator",  dict(use_ml=True,  use_osc=False, use_dir=True,  use_bloc=True,  use_pop=True,  use_loc_norm=True,  use_pos=True,  retune_scale=False)),
        ("wo_DirTrans",    dict(use_ml=True,  use_osc=True,  use_dir=False, use_bloc=False, use_pop=True,  use_loc_norm=True,  use_pos=True,  retune_scale=False)),
        ("wo_LocalMarkov", dict(use_ml=True,  use_osc=True,  use_dir=True,  use_bloc=False, use_pop=True,  use_loc_norm=True,  use_pos=True,  retune_scale=False)),
        ("wo_PopDebias",   dict(use_ml=True,  use_osc=True,  use_dir=True,  use_bloc=True,  use_pop=False, use_loc_norm=True,  use_pos=True,  retune_scale=False)),
        ("wo_LocalNorm",   dict(use_ml=True,  use_osc=True,  use_dir=True,  use_bloc=True,  use_pop=True,  use_loc_norm=False, use_pos=True,  retune_scale=False)),
        ("wo_PosDecay",    dict(use_ml=True,  use_osc=True,  use_dir=True,  use_bloc=True,  use_pop=True,  use_loc_norm=True,  use_pos=False, retune_scale=False)),
    ]
    for name, kw in specs:
        mt, uvt = run_single_ablation(name, **kw)
        abl_res[name] = mt
        abl_uv[name] = uvt

    stats_abl = {}
    p_raw = {}
    for k in abl_uv:
        if k == "Full_Retuned":
            continue
        r = paired_stat_test(abl_uv["Full_Retuned"]["NDCG@10"], abl_uv[k]["NDCG@10"])
        stats_abl[k] = r
        p_raw[k] = r["p_wilcoxon"]
    p_holm = holm_correction(p_raw)
    for k in stats_abl:
        stats_abl[k]["p_wilcoxon_holm"] = p_holm[k]

    # Sensitivity sweeps (alpha, pi_f, gamma, kappa, and H/W on non-Sports or all)
    sens = {"alpha": {}, "pi_f": {}, "gamma": {}, "kappa": {}, "H": {}, "W": {}}
    dm_opt = abl_res["Full_Retuned"]["retuned_cfg"]["dir_mix"]
    bl_opt = abl_res["Full_Retuned"]["retuned_cfg"]["beta_loc"]
    pos_tr_t = np.exp(-feats_te["prof_dj_tr"] / bp["tau_pos_tr"])
    pos_te_t = np.exp(-(feats_te["prof_dj_te"] - 1.0) / bp["tau_pos_tr"])
    pos_sh_t = np.exp(-(feats_te["prof_dj_te"] - 1.0) / bp["tau_short"])
    pos_p_t = np.exp(-feats_te["pair_dj"] / bp["tau_pos_pair"])
    osc_te_t = damped_osc_factor(feats_te["prof_dt_te"], bp["periods"], bp["betas"], bp["kappa"])
    osc_p_t = damped_osc_factor(feats_te["pair_dt"], bp["periods"], bp["betas"], bp["kappa"])

    # Alpha sweep (exact ML with refitted P!)
    for a in (0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 1.00):
        kn = "Pure_Exp" if a >= 0.999 else "ML_Exact"
        ktr = eval_temporal_kernel(feats_te["prof_dt_tr"], s_tau_opt * tau0_te, kn, a)
        kte = eval_temporal_kernel(feats_te["prof_dt_te"], s_tau_opt * tau0_te, kn, a)
        kp = eval_temporal_kernel(feats_te["pair_dt"], (2.0 / 3.0) * s_tau_opt * tau0_te, kn, a)
        P_a, t_a = invert_gram_fast(ktr * pos_tr_t, feats_te, bp["l2_base"])
        ma, _ = eval_cf_batched(
            P_a, t_a, kte * osc_te_t * pos_te_t, kp * osc_p_t * pos_p_t, feats_te,
            d_mix=dm_opt, p_gam=bp["pop_gam"], w_te_short=kte * osc_te_t * pos_sh_t, b_loc=bl_opt,
        )
        sens["alpha"][str(a)] = ma["NDCG@10"]
        del P_a; gc.collect()

    # pi_f sweep
    exp_tr = eval_temporal_kernel(feats_te["prof_dt_tr"], s_tau_opt * tau0_te, "Pure_Exp", None)
    exp_te = eval_temporal_kernel(feats_te["prof_dt_te"], s_tau_opt * tau0_te, "Pure_Exp", None)
    exp_p = eval_temporal_kernel(feats_te["pair_dt"], (2.0 / 3.0) * s_tau_opt * tau0_te, "Pure_Exp", None)
    ml_tr = eval_temporal_kernel(feats_te["prof_dt_tr"], s_tau_opt * tau0_te, "ML_Exact", alpha_opt)
    ml_te = eval_temporal_kernel(feats_te["prof_dt_te"], s_tau_opt * tau0_te, "ML_Exact", alpha_opt)
    ml_p = eval_temporal_kernel(feats_te["pair_dt"], (2.0 / 3.0) * s_tau_opt * tau0_te, "ML_Exact", alpha_opt)
    for pf in (0.0, 0.25, 0.50, 0.75, 1.00):
        vtr = (1.0 - pf) * exp_tr + pf * ml_tr
        vte = (1.0 - pf) * exp_te + pf * ml_te
        vp = (1.0 - pf) * exp_p + pf * ml_p
        P_p, t_p = invert_gram_fast(vtr * pos_tr_t, feats_te, bp["l2_base"])
        mp, _ = eval_cf_batched(
            P_p, t_p, vte * osc_te_t * pos_te_t, vp * osc_p_t * pos_p_t, feats_te,
            d_mix=dm_opt, p_gam=bp["pop_gam"], w_te_short=vte * osc_te_t * pos_sh_t, b_loc=bl_opt,
        )
        sens["pi_f"][str(pf)] = mp["NDCG@10"]
        del P_p; gc.collect()

    # gamma (L2 reg) sweep
    for gm in (50.0, 150.0, 250.0, 500.0, 1000.0):
        P_g, t_g = invert_gram_fast(ml_tr * pos_tr_t, feats_te, gm)
        mg, _ = eval_cf_batched(
            P_g, t_g, ml_te * osc_te_t * pos_te_t, ml_p * osc_p_t * pos_p_t, feats_te,
            d_mix=dm_opt, p_gam=bp["pop_gam"], w_te_short=ml_te * osc_te_t * pos_sh_t, b_loc=bl_opt,
        )
        sens["gamma"][str(int(gm))] = mg["NDCG@10"]
        del P_g; gc.collect()

    # kappa sweep (shares single P!)
    P_k, t_k = invert_gram_fast(ml_tr * pos_tr_t, feats_te, bp["l2_base"])
    for kp_v in (0.5, 1.0, 2.5, 5.0, 10.0):
        ote_k = damped_osc_factor(feats_te["prof_dt_te"], bp["periods"], bp["betas"], kp_v)
        op_k = damped_osc_factor(feats_te["pair_dt"], bp["periods"], bp["betas"], kp_v)
        mk, _ = eval_cf_batched(
            P_k, t_k, ml_te * ote_k * pos_te_t, ml_p * op_k * pos_p_t, feats_te,
            d_mix=dm_opt, p_gam=bp["pop_gam"], w_te_short=ml_te * ote_k * pos_sh_t, b_loc=bl_opt,
        )
        sens["kappa"][str(kp_v)] = mk["NDCG@10"]
    del P_k; gc.collect()

    # H and W sweeps (rebuild features cleanly)
    for H_v in (15, 35, 60):
        ft_h = build_cf_features(seqs, num_items, W=15, H=H_v, use_target_tnow=False)
        t0h = ft_h["tau0"]
        ktr_h = eval_temporal_kernel(ft_h["prof_dt_tr"], s_tau_opt * t0h, "ML_Exact", alpha_opt)
        kte_h = eval_temporal_kernel(ft_h["prof_dt_te"], s_tau_opt * t0h, "ML_Exact", alpha_opt)
        kp_h = eval_temporal_kernel(ft_h["pair_dt"], (2.0 / 3.0) * s_tau_opt * t0h, "ML_Exact", alpha_opt)
        pt_h = np.exp(-ft_h["prof_dj_tr"] / bp["tau_pos_tr"])
        pte_h = np.exp(-(ft_h["prof_dj_te"] - 1.0) / bp["tau_pos_tr"])
        psh_h = np.exp(-(ft_h["prof_dj_te"] - 1.0) / bp["tau_short"])
        pp_h = np.exp(-ft_h["pair_dj"] / bp["tau_pos_pair"])
        ote_h = damped_osc_factor(ft_h["prof_dt_te"], bp["periods"], bp["betas"], bp["kappa"])
        op_h = damped_osc_factor(ft_h["pair_dt"], bp["periods"], bp["betas"], bp["kappa"])
        Ph, th = invert_gram_fast(ktr_h * pt_h, ft_h, bp["l2_base"])
        mh, _ = eval_cf_batched(
            Ph, th, kte_h * ote_h * pte_h, kp_h * op_h * pp_h, ft_h,
            d_mix=dm_opt, p_gam=bp["pop_gam"], w_te_short=kte_h * ote_h * psh_h, b_loc=bl_opt,
        )
        sens["H"][str(H_v)] = mh["NDCG@10"]
        del Ph; gc.collect()

    for W_v in (5, 15, 25):
        ft_w = build_cf_features(seqs, num_items, W=W_v, H=35, use_target_tnow=False)
        t0w = ft_w["tau0"]
        ktr_w = eval_temporal_kernel(ft_w["prof_dt_tr"], s_tau_opt * t0w, "ML_Exact", alpha_opt)
        kte_w = eval_temporal_kernel(ft_w["prof_dt_te"], s_tau_opt * t0w, "ML_Exact", alpha_opt)
        kp_w = eval_temporal_kernel(ft_w["pair_dt"], (2.0 / 3.0) * s_tau_opt * t0w, "ML_Exact", alpha_opt)
        pt_w = np.exp(-ft_w["prof_dj_tr"] / bp["tau_pos_tr"])
        pte_w = np.exp(-(ft_w["prof_dj_te"] - 1.0) / bp["tau_pos_tr"])
        psh_w = np.exp(-(ft_w["prof_dj_te"] - 1.0) / bp["tau_short"])
        pp_w = np.exp(-ft_w["pair_dj"] / bp["tau_pos_pair"])
        ote_w = damped_osc_factor(ft_w["prof_dt_te"], bp["periods"], bp["betas"], bp["kappa"])
        op_w = damped_osc_factor(ft_w["pair_dt"], bp["periods"], bp["betas"], bp["kappa"])
        Pw, tw = invert_gram_fast(ktr_w * pt_w, ft_w, bp["l2_base"])
        mw, _ = eval_cf_batched(
            Pw, tw, kte_w * ote_w * pte_w, kp_w * op_w * pp_w, ft_w,
            d_mix=dm_opt, p_gam=bp["pop_gam"], w_te_short=kte_w * ote_w * psh_w, b_loc=bl_opt,
        )
        sens["W"][str(W_v)] = mw["NDCG@10"]
        del Pw; gc.collect()

    print(f"    [Sensitivity alpha]: {sens['alpha']}")
    print(f"    [Sensitivity pi_f ]: {sens['pi_f']}")
    print(f"    [Sensitivity gamma]: {sens['gamma']}")
    return {"ablations": abl_res, "stats_Full_vs_ablations": stats_abl, "sensitivity": sens}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_PATHS.keys()))
    args = parser.parse_args()

    t0 = time.time()
    out_path = os.path.join(P0_RES_DIR, "e2_e3_e4_results.json")
    all_out = {}
    if os.path.exists(out_path):
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                all_out = json.load(f)
        except Exception:
            all_out = {}

    for ds_name in args.datasets:
        if ds_name in all_out and "e4_ablation_sensitivity" in all_out[ds_name]:
            print(f"Skipping already completed {ds_name}...")
            continue
        ds_t0 = time.time()
        print("\n" + "=" * 76)
        print(f"RUNNING E2 + E3 + E4 ON DATASET: {ds_name}")
        print("=" * 76, flush=True)

        seqs, n_u, n_i = load_dataset(ds_name)
        val_seqs = build_val_sequences(seqs)
        feats_val = build_cf_features(val_seqs, n_i, W=15, H=35, use_target_tnow=False)
        feats_te = build_cf_features(seqs, n_i, W=15, H=35, use_target_tnow=False)
        bp = get_base_params(ds_name)

        e2 = run_e2_dataset(ds_name, feats_val, feats_te, bp)
        e3 = run_e3_dataset(ds_name, seqs, val_seqs, n_i, feats_val, feats_te, bp, e2["best_ML_cfg_with_osc"])
        e4 = run_e4_dataset(ds_name, seqs, val_seqs, n_i, feats_val, feats_te, bp, e2["best_ML_cfg_with_osc"])

        all_out[ds_name] = {
            "e2_kernel_replacement": e2,
            "e3_oscillator_controls": e3,
            "e4_ablation_sensitivity": e4,
            "elapsed_sec": round(time.time() - ds_t0, 1),
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_out, f, indent=2, ensure_ascii=False)
        print(f"  >>> Saved {ds_name} E2+E3+E4 in {time.time() - ds_t0:.1f}s!", flush=True)

    print(f"\nALL E2 + E3 + E4 DONE in {time.time() - t0:.1f}s! Saved to {out_path}")


if __name__ == "__main__":
    main()
