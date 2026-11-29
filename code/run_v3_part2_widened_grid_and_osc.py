import os
import gc
import time
import json
import argparse
import numpy as np
import scipy.sparse as sp
import torch

from core import (
    P0_RES_DIR,
    ALL_DATASET_PATHS,
    FINE_TS_DATASETS,
    EXACT_ML,
    eval_temporal_kernel,
    damped_osc_factor,
    load_dataset,
    build_val_sequences,
    paired_stat_test,
    holm_correction,
)
from run_e1_closed_form import compute_causal_trend_counts
from run_a2_tale_kernels_complete import (
    preextract_tale_pairs,
    run_tale_kernel_unified,
)


# Equal-budget widened 9-point shape grids (27 configs = 3 tau x 9 shape per 2-param kernel!)
WIDENED_8KERNELS = {
    "Pure_Exp":        [None],  # uses 9-point tau grid below
    "TALE_Clipped":    [0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80],
    "Simple_PowerLaw": [0.05, 0.15, 0.35, 0.50, 0.65, 0.85, 1.00, 1.50, 2.50],
    "Stretched_Exp":   [0.10, 0.20, 0.30, 0.45, 0.55, 0.65, 0.80, 0.90, 0.95],
    "Log_Decay":       [0.10, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 3.00, 5.00],
    "Multi_Exp_K4":    [0.10, 0.20, 0.30, 0.45, 0.55, 0.65, 0.80, 0.90, 0.95],
    "Multi_Exp_K8":    [0.10, 0.20, 0.30, 0.45, 0.55, 0.65, 0.80, 0.90, 0.95],
    "ML_Exact":        [0.10, 0.20, 0.30, 0.45, 0.55, 0.65, 0.80, 0.90, 0.95],
}

CURVE_KERNELS = ["ML_Exact", "TALE_Clipped", "Stretched_Exp", "Log_Decay", "Simple_PowerLaw"]


def get_tau_grids(ds_name, tau0, is_fine):
    """Returns (tau_cands_3, pure_exp_tau_9) strictly superseding original Table 6 grids."""
    if is_fine:
        if ds_name == "MovieLens-1M":
            tau_3 = [tau0, tau0 * 5.0, 0.05]
            exp_9 = [tau0 * 0.2, tau0, tau0 * 5.0, 0.01, 0.05, 0.5, 2.5, 10.0, 50.0]
        else:
            t_min = max(tau0, 0.05)
            tau_3 = [t_min, 0.5, 2.5]
            if ds_name == "Gowalla":
                # tau0 = 0.6137 > 0.5, keep exact original order [0.6137, 0.5, 2.5] for 3-grid
                exp_9 = [0.02, 0.1, 0.25, 0.5, t_min, 2.5, 10.0, 50.0, 250.0]
            elif ds_name == "Foursquare-TKY":
                exp_9 = [0.01, 0.03, t_min, 0.25, 0.5, 2.5, 10.0, 50.0, 250.0]
            else:  # KuaiRec
                exp_9 = [0.005, 0.02, t_min, 0.2, 0.5, 2.5, 10.0, 50.0, 250.0]
    else:
        tau_3 = [0.5, 10.0, 100.0]
        exp_9 = [0.1, 0.5, 2.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0]
    return tau_3, exp_9


def shuffle_user_gaps(sequences, seed=42):
    """Permute inter-event gaps within each user's training history while preserving item order and total span."""
    rng = np.random.default_rng(seed)
    out = []
    for seq in sequences:
        if len(seq) < 4:
            out.append(list(seq))
            continue
        tr = seq[:-1]
        ts = np.array([x[0] for x in tr], dtype=np.float64)
        gaps = np.diff(ts)
        rng.shuffle(gaps)
        new_ts = np.concatenate([[ts[0]], ts[0] + np.cumsum(gaps)])
        new_seq = [(float(new_ts[k]), tr[k][1]) for k in range(len(tr))]
        last_gap = max(0.0, seq[-1][0] - seq[-2][0])
        new_seq.append((float(new_ts[-1] + last_gap), seq[-1][1]))
        out.append(new_seq)
    return out


def run_periodic_ablation_for_cfg(seqs, n_i, reg, tau_tr, alpha_tr, beta, tau_inf, win_days, tc_te, pre_te, eval_unmasked):
    """Run all 7 unified periodic ablation variants on TALE + ML_Exact."""
    osc_variants = {
        "No_Osc": None,
        "Full_Osc_1d_7d": {"periods": [1.0, 7.0], "betas": [0.25, 0.25], "kappa": 2.5, "envelope_only": False},
        "Envelope_Only": {"periods": [1.0, 7.0], "betas": [0.25, 0.25], "kappa": 2.5, "envelope_only": True},
        "Single_1d": {"periods": [1.0], "betas": [0.35], "kappa": 2.5, "envelope_only": False},
        "Single_7d": {"periods": [7.0], "betas": [0.35], "kappa": 2.5, "envelope_only": False},
        "Random_Per_1": {"periods": [1.37, 5.13], "betas": [0.25, 0.25], "kappa": 2.5, "envelope_only": False},
        "Random_Per_2": {"periods": [0.63, 9.41], "betas": [0.25, 0.25], "kappa": 2.5, "envelope_only": False},
        "Random_Per_3": {"periods": [1.73, 4.29], "betas": [0.25, 0.25], "kappa": 2.5, "envelope_only": False},
    }
    osc_m, osc_u, uvm, uvu = {}, {}, {}, {}
    for oname, ocfg in osc_variants.items():
        mm, vm, mu, vu = run_tale_kernel_unified(
            seqs, n_i, 50, reg, tau_tr, "ML_Exact", alpha_tr, beta, tau_inf, tc_te,
            eval_unmasked=eval_unmasked, osc_cfg=ocfg, pre=pre_te,
        )
        osc_m[oname] = mm
        uvm[oname] = vm
        if eval_unmasked:
            osc_u[oname] = mu
            uvu[oname] = vu

    # Shuffled_TS control (No_Osc on gap-shuffled timestamps)
    shuf_seqs = shuffle_user_gaps(seqs, seed=42)
    tc_shuf = compute_causal_trend_counts(shuf_seqs, window_days=win_days)
    mm_s, vm_s, mu_s, vu_s = run_tale_kernel_unified(
        shuf_seqs, n_i, 50, reg, tau_tr, "ML_Exact", alpha_tr, beta, tau_inf, tc_shuf,
        eval_unmasked=eval_unmasked, osc_cfg=None,
    )
    osc_m["Shuffled_TS"] = mm_s
    uvm["Shuffled_TS"] = vm_s
    if eval_unmasked:
        osc_u["Shuffled_TS"] = mu_s
        uvu["Shuffled_TS"] = vu_s

    # Aggregate random periods
    rand_m_n10 = np.mean([uvm[f"Random_Per_{k}"]["NDCG@10"] for k in (1, 2, 3)], axis=0)
    rand_m_r10 = np.mean([uvm[f"Random_Per_{k}"]["Recall@10"] for k in (1, 2, 3)], axis=0)
    osc_m["Random_Per_Avg3"] = {
        "NDCG@10": round(float(np.mean(rand_m_n10)), 4),
        "Recall@10": round(float(np.mean(rand_m_r10)), 4),
    }
    uvm["Random_Per_Avg3"] = {"NDCG@10": rand_m_n10}
    stats_m = {}
    p_m = {}
    for c in ("No_Osc", "Envelope_Only", "Single_1d", "Single_7d", "Random_Per_Avg3", "Shuffled_TS"):
        st = paired_stat_test(uvm["Full_Osc_1d_7d"]["NDCG@10"], uvm[c]["NDCG@10"])
        stats_m[f"Full_vs_{c}"] = st
        p_m[f"Full_vs_{c}"] = st["p_wilcoxon"]
    ph_m = holm_correction(p_m)
    for k in stats_m:
        stats_m[k]["p_holm"] = ph_m[k]

    res = {"cfg": {"tau_train": tau_tr, "alpha": alpha_tr}, "masked": osc_m, "stats_masked": stats_m}
    if eval_unmasked:
        rand_u_n10 = np.mean([uvu[f"Random_Per_{k}"]["NDCG@10"] for k in (1, 2, 3)], axis=0)
        rand_u_r10 = np.mean([uvu[f"Random_Per_{k}"]["Recall@10"] for k in (1, 2, 3)], axis=0)
        osc_u["Random_Per_Avg3"] = {
            "NDCG@10": round(float(np.mean(rand_u_n10)), 4),
            "Recall@10": round(float(np.mean(rand_u_r10)), 4),
        }
        uvu["Random_Per_Avg3"] = {"NDCG@10": rand_u_n10}
        stats_u = {}
        p_u = {}
        for c in ("No_Osc", "Envelope_Only", "Single_1d", "Single_7d", "Random_Per_Avg3", "Shuffled_TS"):
            st = paired_stat_test(uvu["Full_Osc_1d_7d"]["NDCG@10"], uvu[c]["NDCG@10"])
            stats_u[f"Full_vs_{c}"] = st
            p_u[f"Full_vs_{c}"] = st["p_wilcoxon"]
        ph_u = holm_correction(p_u)
        for k in stats_u:
            stats_u[k]["p_holm"] = ph_u[k]
        res["unmasked"] = osc_u
        res["stats_unmasked"] = stats_u
    return res


def run_dataset(ds_name, ra_8k_ds):
    print("\n" + "=" * 78)
    print(f"P1-1 WIDENED GRID (27 cfgs/kernel) + P0-4 UNIFIED TALE PERIODIC ABLATION: {ds_name}")
    print("=" * 78, flush=True)
    seqs, n_u, n_i = load_dataset(ds_name)
    val_seqs = build_val_sequences(seqs)
    is_fine = ds_name in FINE_TS_DATASETS
    eval_unmasked = ds_name in ("KuaiRec", "Foursquare-TKY", "Gowalla")
    base_cfg = ra_8k_ds["base_tale_cfg"]
    reg, beta, tau_inf, win_days, tau0 = (
        base_cfg["reg_weight"], base_cfg["beta"], base_cfg["tau_inf"], base_cfg["window_days"], base_cfg["tau0"]
    )

    tc_val = compute_causal_trend_counts(val_seqs, window_days=win_days)
    tc_te = compute_causal_trend_counts(seqs, window_days=win_days)
    pre_val = preextract_tale_pairs(val_seqs, 50, tc_val)
    pre_te = preextract_tale_pairs(seqs, 50, tc_te)

    tau_3, exp_9 = get_tau_grids(ds_name, tau0, is_fine)

    res_masked, uv_masked = {}, {}
    res_unmasked, uv_unmasked = {}, {}
    val_curves_m, val_curves_u = {}, {}
    test_curves_m, test_curves_u = {}, {}

    for kn, pars in WIDENED_8KERNELS.items():
        t_k0 = time.time()
        scales_use = exp_9 if kn == "Pure_Exp" else tau_3
        best_v_m, best_c_m = -1.0, None
        best_v_u, best_c_u = -1.0, None
        per_p_best_m = {}
        per_p_best_u = {}

        for p in pars:
            bp_m, btau_m = -1.0, None
            bp_u, btau_u = -1.0, None
            for tt in scales_use:
                mv, _, mvu, _ = run_tale_kernel_unified(
                    val_seqs, n_i, 50, reg, tt, kn, p, beta, tau_inf, tc_val, eval_unmasked=eval_unmasked, pre=pre_val
                )
                if mv["NDCG@10"] > bp_m:
                    bp_m, btau_m = mv["NDCG@10"], tt
                if mv["NDCG@10"] > best_v_m:
                    best_v_m, best_c_m = mv["NDCG@10"], (tt, p)
                if eval_unmasked:
                    if mvu["NDCG@10"] > bp_u:
                        bp_u, btau_u = mvu["NDCG@10"], tt
                    if mvu["NDCG@10"] > best_v_u:
                        best_v_u, best_c_u = mvu["NDCG@10"], (tt, p)
            if p is not None:
                per_p_best_m[str(p)] = {"val_NDCG10": round(bp_m, 4), "best_tau": btau_m}
                if eval_unmasked:
                    per_p_best_u[str(p)] = {"val_NDCG10": round(bp_u, 4), "best_tau": btau_u}

        # Evaluate global validation winner on test
        mt, uvt, mtu, uvtu = run_tale_kernel_unified(
            seqs, n_i, 50, reg, best_c_m[0], kn, best_c_m[1], beta, tau_inf, tc_te, eval_unmasked=eval_unmasked, pre=pre_te
        )
        at_bound_m = False
        if len(pars) > 1:
            at_bound_m = (best_c_m[1] == pars[0]) or (best_c_m[1] == pars[-1])
        mt["best_cfg"] = {"tau_train": best_c_m[0], "param": best_c_m[1]}
        mt["val_NDCG10"] = round(best_v_m, 4)
        mt["at_shape_boundary"] = at_bound_m
        res_masked[kn] = mt
        uv_masked[kn] = uvt

        if eval_unmasked:
            if best_c_u != best_c_m:
                _, _, mtu, uvtu = run_tale_kernel_unified(
                    seqs, n_i, 50, reg, best_c_u[0], kn, best_c_u[1], beta, tau_inf, tc_te, eval_unmasked=True, pre=pre_te
                )
            at_bound_u = False
            if len(pars) > 1:
                at_bound_u = (best_c_u[1] == pars[0]) or (best_c_u[1] == pars[-1])
            mtu["best_cfg"] = {"tau_train": best_c_u[0], "param": best_c_u[1]}
            mtu["val_NDCG10"] = round(best_v_u, 4)
            mtu["at_shape_boundary"] = at_bound_u
            res_unmasked[kn] = mtu
            uv_unmasked[kn] = uvtu

        if kn in CURVE_KERNELS:
            val_curves_m[kn] = per_p_best_m
            if eval_unmasked:
                val_curves_u[kn] = per_p_best_u
            # Also evaluate test NDCG@10 across all 9 shape points for primary mode (for Fig6 sensitivity plot!)
            primary_unm = ds_name in ("Foursquare-TKY", "Gowalla")
            tc_dict = {}
            for p in pars:
                pk = str(p)
                t_use = per_p_best_u[pk]["best_tau"] if primary_unm else per_p_best_m[pk]["best_tau"]
                if (t_use, p) == (best_c_u if primary_unm else best_c_m):
                    val_t = mtu["NDCG@10"] if primary_unm else mt["NDCG@10"]
                else:
                    mt_p, _, mtu_p, _ = run_tale_kernel_unified(
                        seqs, n_i, 50, reg, t_use, kn, p, beta, tau_inf, tc_te, eval_unmasked=primary_unm, pre=pre_te
                    )
                    val_t = mtu_p["NDCG@10"] if primary_unm else mt_p["NDCG@10"]
                tc_dict[pk] = {
                    "tau": t_use,
                    "val_NDCG10": per_p_best_u[pk]["val_NDCG10"] if primary_unm else per_p_best_m[pk]["val_NDCG10"],
                    "test_NDCG10": round(val_t, 4),
                }
            if primary_unm:
                test_curves_u[kn] = tc_dict
            else:
                test_curves_m[kn] = tc_dict

        el = time.time() - t_k0
        if eval_unmasked:
            print(
                f"  {kn:15s} | M: N@10={mt['NDCG@10']:6.3f} (cfg={best_c_m}, bnd={at_bound_m}) | "
                f"U: N@10={mtu['NDCG@10']:6.3f} (cfg={best_c_u}, bnd={at_bound_u}) | {el:.1f}s",
                flush=True,
            )
        else:
            print(
                f"  {kn:15s} | M: N@10={mt['NDCG@10']:6.3f} (R@10={mt['Recall@10']:6.3f}, cfg={best_c_m}, bnd={at_bound_m}) | {el:.1f}s",
                flush=True,
            )

    def make_stats(uv_map):
        st, p_raw = {}, {}
        for kn in uv_map:
            if kn == "ML_Exact":
                continue
            r = paired_stat_test(uv_map["ML_Exact"]["NDCG@10"], uv_map[kn]["NDCG@10"])
            st[kn] = r
            p_raw[kn] = r["p_wilcoxon"]
        ph = holm_correction(p_raw)
        for kn in st:
            st[kn]["p_wilcoxon_holm"] = ph[kn]
        return st

    stats_m = make_stats(uv_masked)
    stats_u = make_stats(uv_unmasked) if eval_unmasked else None

    # P0-4: Unified Periodic Ablation on TALE + ML_Exact (primary evaluation mode!)
    print(f"\n  --- P0-4 Unified TALE+ML_Exact Periodic Ablation on {ds_name} ---", flush=True)
    primary_unm = ds_name in ("Foursquare-TKY", "Gowalla")
    # 1. Using exact widened-grid optimal ML_Exact cfg for primary mode
    w_cfg = res_unmasked["ML_Exact"]["best_cfg"] if primary_unm else res_masked["ML_Exact"]["best_cfg"]
    osc_widened = run_periodic_ablation_for_cfg(
        seqs, n_i, reg, w_cfg["tau_train"], w_cfg["param"], beta, tau_inf, win_days, tc_te, pre_te, eval_unmasked=primary_unm
    )
    tag_p = "unmasked" if primary_unm else "masked"
    od = osc_widened[tag_p]
    print(
        f"  [Widened ML cfg={w_cfg}] No_Osc={od['No_Osc']['NDCG@10']:.3f} | Full={od['Full_Osc_1d_7d']['NDCG@10']:.3f} | "
        f"Env={od['Envelope_Only']['NDCG@10']:.3f} | 1d={od['Single_1d']['NDCG@10']:.3f} | "
        f"7d={od['Single_7d']['NDCG@10']:.3f} | Rand3={od['Random_Per_Avg3']['NDCG@10']:.3f} | Shuf={od['Shuffled_TS']['NDCG@10']:.3f}",
        flush=True,
    )

    # 2. Also run with original 3x3 ML_Exact cfg if different (guarantees zero mismatch under either table convention!)
    orig_cfg = ra_8k_ds["unmasked_results"]["ML_Exact"]["best_cfg"] if primary_unm else ra_8k_ds["masked_results"]["ML_Exact"]["best_cfg"]
    if (orig_cfg["tau_train"], orig_cfg["param"]) != (w_cfg["tau_train"], w_cfg["param"]):
        osc_orig3x3 = run_periodic_ablation_for_cfg(
            seqs, n_i, reg, orig_cfg["tau_train"], orig_cfg["param"], beta, tau_inf, win_days, tc_te, pre_te, eval_unmasked=primary_unm
        )
        od2 = osc_orig3x3[tag_p]
        print(
            f"  [Orig3x3 ML cfg={orig_cfg}] No_Osc={od2['No_Osc']['NDCG@10']:.3f} | Full={od2['Full_Osc_1d_7d']['NDCG@10']:.3f} | "
            f"Env={od2['Envelope_Only']['NDCG@10']:.3f} | 1d={od2['Single_1d']['NDCG@10']:.3f} | "
            f"7d={od2['Single_7d']['NDCG@10']:.3f} | Rand3={od2['Random_Per_Avg3']['NDCG@10']:.3f} | Shuf={od2['Shuffled_TS']['NDCG@10']:.3f}",
            flush=True,
        )
    else:
        osc_orig3x3 = osc_widened

    return {
        "base_tale_cfg": base_cfg,
        "tau_grids": {"tau_3": tau_3, "pure_exp_9": exp_9},
        "widened_masked": res_masked,
        "widened_masked_stats": stats_m,
        "widened_unmasked": res_unmasked if eval_unmasked else None,
        "widened_unmasked_stats": stats_u,
        "val_curves_masked": val_curves_m,
        "val_curves_unmasked": val_curves_u if eval_unmasked else None,
        "sensitivity_curve_primary": test_curves_u if primary_unm else test_curves_m,
        "osc_ablation_widened_cfg": osc_widened,
        "osc_ablation_orig3x3_cfg": osc_orig3x3,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["MovieLens-1M", "KuaiRec", "Foursquare-TKY", "Amazon_Toys", "Amazon_Beauty", "Amazon_Sports", "Gowalla"],
    )
    args = parser.parse_args()

    # Pre-warm all 9 ML_Exact splines first
    print("Pre-warming ExactMittagLefflerCache for all 9 alpha values...", flush=True)
    for a in WIDENED_8KERNELS["ML_Exact"]:
        EXACT_ML.evaluate(np.array([1.0]), a)
    print("Splines ready!", flush=True)

    ra_8k = json.load(open(os.path.join(P0_RES_DIR, "route_a_tale_8kernels_results.json"), encoding="utf-8"))
    out_path = os.path.join(P0_RES_DIR, "v3_part2_widened_and_osc_results.json")
    all_out = {}
    if os.path.exists(out_path):
        try:
            all_out = json.load(open(out_path, encoding="utf-8"))
        except Exception:
            all_out = {}

    for ds in args.datasets:
        if ds in all_out and "widened_masked" in all_out[ds]:
            print(f"[Skip] {ds} already completed.", flush=True)
            continue
        all_out[ds] = run_dataset(ds, ra_8k[ds])
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_out, f, indent=2, ensure_ascii=False)
        print(f"  >>> Saved {ds} to {out_path}", flush=True)


if __name__ == "__main__":
    main()
