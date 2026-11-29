import os
import gc
import time
import json
import math
import numpy as np
from scipy.optimize import least_squares

from core import (
    P0_RES_DIR,
    DATASET_PATHS,
    FINE_TS_DATASETS,
    EXACT_ML,
    mittag_leffler_exact,
    mittag_leffler_quad24_old,
    load_dataset,
    build_cf_features,
    invert_gram_fast,
    eval_cf_batched,
    damped_osc_factor,
    paired_stat_test,
)


def run_e5_quadrature_audit():
    print("\n" + "=" * 72)
    print("STEP E5-1: Mittag-Leffler Quadrature Accuracy Verification")
    print("=" * 72)
    alphas = [0.35, 0.50, 0.65, 0.80]
    xs = [1e-4, 1e-2, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6, 1e8]
    rows = []
    max_exact_err = 0.0
    for a in alphas:
        for x in xs:
            ref = EXACT_ML._ref_scalar(a, x)
            val_new = float(mittag_leffler_exact(x, a))
            val_old = float(mittag_leffler_quad24_old(x, a, n_nodes=24))
            err_new = abs(val_new - ref) / max(ref, 1e-300)
            err_old = abs(val_old - ref) / max(ref, 1e-300)
            max_exact_err = max(max_exact_err, err_new)
            rows.append({
                "alpha": a,
                "x": x,
                "ref_quad1e12": ref,
                "exact_spline": val_new,
                "rel_err_exact": err_new,
                "old_quad24": val_old,
                "rel_err_old24": err_old,
            })
        # Print concise summary for key x values
        sub = [r for r in rows if r["alpha"] == a and r["x"] in (1.0, 10.0, 100.0, 1e3, 1e4, 1e5)]
        print(f"\n  alpha={a:.2f}:")
        for r in sub:
            print(
                f"    x={r['x']:8.1f} | ref={r['ref_quad1e12']:.4e} | "
                f"new={r['exact_spline']:.4e} (err={r['rel_err_exact']:.2e}) | "
                f"old24={r['old_quad24']:.4e} (err={r['rel_err_old24']*100:6.2f}%)"
            )
    print(f"\n  >>> Max relative error of new Exact ML across all 44 test points: {max_exact_err:.3e}")
    assert max_exact_err < 1e-6, f"Exact ML error too large: {max_exact_err}"
    return {"max_rel_err_exact": max_exact_err, "points": rows}


def refit_table1_dataset(ds_name, sequences):
    """
    Refits the empirical log-density curve using multi-start trust-region
    optimization across 6 candidate kernels (Exp, TALE-Clipped, Simple Power-Law,
    Stretched Exp, Log-Decay, Exact Mittag-Leffler) and computes R^2, RMSE, AIC, BIC.
    Guarantees nested R^2_TALE >= R^2_Exp.
    """
    min_day = 1.0 if "Amazon" in ds_name else 1e-2
    bins = np.logspace(np.log10(min_day), np.log10(1000.0), 26)
    bin_centers = np.sqrt(bins[:-1] * bins[1:])
    pair_dt_counts = np.zeros(25, dtype=np.float64)
    all_dt = []

    for seq in sequences:
        ts = np.array([x[0] for x in seq], dtype=np.float64)
        dts_pos = np.diff(ts)
        dts_pos = dts_pos[dts_pos > 0]
        if len(dts_pos) > 0:
            all_dt.append(dts_pos / 86400.0)
        L = len(seq)
        start = max(0, L - 40)
        ts_sub = ts[start:] / 86400.0
        n = len(ts_sub)
        if n >= 2:
            dt_mat = ts_sub[:, None] - ts_sub[None, :]
            tril_i, tril_j = np.tril_indices(n, k=-1)
            lags = dt_mat[tril_i, tril_j]
            lags_v = lags[lags >= min_day]
            if len(lags_v) > 0:
                hist, _ = np.histogram(lags_v, bins=bins)
                pair_dt_counts += hist

    bin_widths = np.diff(bins)
    density = pair_dt_counts / (bin_widths * np.sum(pair_dt_counts) + 1e-12)
    valid_mask = pair_dt_counts > 50
    x_data = bin_centers[valid_mask]
    y_data = density[valid_mask] / density[valid_mask][0]
    log_y = np.log(y_data + 1e-12)
    n_pts = len(x_data)
    ss_tot = float(np.sum((log_y - np.mean(log_y)) ** 2)) + 1e-12

    def fit_multistart(fn, bounds_lo, bounds_hi, starts):
        best_cost = float("inf")
        best_p = None
        best_pred = None
        for p0 in starts:
            p0_clip = np.clip(p0, np.array(bounds_lo) + 1e-9, np.array(bounds_hi) - 1e-9)
            try:
                res = least_squares(
                    lambda p: fn(x_data, p) - log_y,
                    p0_clip,
                    bounds=(bounds_lo, bounds_hi),
                    max_nfev=4000,
                )
                pred = fn(x_data, res.x)
                rss = float(np.sum((pred - log_y) ** 2))
                if rss < best_cost:
                    best_cost = rss
                    best_p = res.x.tolist()
                    best_pred = pred
            except Exception:
                continue
        r2 = 1.0 - best_cost / ss_tot
        rmse = math.sqrt(best_cost / n_pts)
        k_par = len(bounds_lo)
        # Gaussian log-likelihood AIC / BIC (with variance parameter => k+1, standard regression form)
        aic = n_pts * math.log(max(best_cost / n_pts, 1e-30)) + 2 * (k_par + 1)
        bic = n_pts * math.log(max(best_cost / n_pts, 1e-30)) + (k_par + 1) * math.log(n_pts)
        return {
            "params": [round(float(v), 6) for v in best_p],
            "k_params": k_par,
            "R2": round(r2, 4),
            "RMSE": round(rmse, 4),
            "AIC": round(aic, 2),
            "BIC": round(bic, 2),
        }

    # 1. Pure Exp: a * exp(-lam * x)
    def f_exp(x, p):
        return np.log(np.maximum(p[0] * np.exp(-p[1] * x), 1e-15))

    res_exp = fit_multistart(
        f_exp,
        [1e-4, 1e-6],
        [1e3, 1e3],
        [[1.0, 0.01], [0.5, 0.05], [0.1, 0.005], [2.0, 0.2], [0.05, 0.002]],
    )

    # 2. TALE Clipped Exp: max(a * exp(-lam * x), eps) — seeded from Pure Exp optimum!
    def f_tale(x, p):
        return np.log(np.maximum(np.maximum(p[0] * np.exp(-p[1] * x), p[2]), 1e-15))

    p_exp = res_exp["params"]
    res_tale = fit_multistart(
        f_tale,
        [1e-4, 1e-6, 1e-12],
        [1e3, 1e3, 0.99],
        [
            [p_exp[0], p_exp[1], 1e-11],
            [p_exp[0], p_exp[1], 1e-5],
            [1.0, 0.1, 1e-4],
            [1.0, 0.5, 1e-3],
            [0.5, 0.05, 1e-5],
            [2.0, 1.0, 1e-4],
        ],
    )
    assert res_tale["R2"] >= res_exp["R2"] - 1e-4, f"Monotonicity violated on {ds_name}!"

    # 3. Simple Power-Law: a * (1 + lam * x)^(-alpha)
    def f_pl(x, p):
        return np.log(np.maximum(p[0] * np.power(1.0 + p[1] * x, -p[2]), 1e-15))

    res_pl = fit_multistart(
        f_pl,
        [1e-3, 1e-4, 0.05],
        [1e3, 1e4, 5.0],
        [[1.0, 1.0, 1.0], [1.0, 10.0, 1.5], [1.0, 0.1, 1.2], [2.0, 50.0, 1.0], [1.0, 0.5, 0.7]],
    )

    # 4. Stretched Exp (FuXi-gamma family): a * exp(-(lam * x)^beta)
    def f_se(x, p):
        return np.log(np.maximum(p[0] * np.exp(-np.power(p[1] * x, p[2])), 1e-15))

    res_se = fit_multistart(
        f_se,
        [1e-3, 1e-5, 0.05],
        [1e4, 1e4, 1.5],
        [[1.0, 1.0, 0.3], [5.0, 10.0, 0.2], [1.0, 0.1, 0.5], [10.0, 50.0, 0.15], [1.0, 0.5, 0.4]],
    )

    # 5. Log Decay: a * (1 + ln(1 + lam * x))^(-c)
    def f_log(x, p):
        return np.log(np.maximum(p[0] * np.power(1.0 + np.log1p(p[1] * x), -p[2]), 1e-15))

    res_log = fit_multistart(
        f_log,
        [1e-3, 1e-4, 0.1],
        [1e3, 1e5, 20.0],
        [[1.0, 1.0, 3.0], [1.0, 10.0, 4.0], [1.0, 0.1, 5.0], [2.0, 100.0, 3.0]],
    )

    # 6. Exact Mittag-Leffler: a * E_alpha(-(lam * x)^alpha)
    # Note: least_squares calls finite-diff on alpha -> use continuous grid or coarse-to-fine over alpha!
    best_ml_cost = float("inf")
    best_ml = None
    for alpha_cand in np.linspace(0.15, 0.95, 17):
        # Fix alpha and optimize (a, lam) cleanly with exact ML spline
        def f_ml_fixed(x, p):
            val = p[0] * mittag_leffler_exact(p[1] * x, alpha_cand)
            return np.log(np.maximum(val, 1e-15))

        for p0 in ([1.0, 0.5], [1.0, 5.0], [1.0, 50.0], [2.0, 0.05]):
            try:
                res = least_squares(
                    lambda p: f_ml_fixed(x_data, p) - log_y,
                    p0,
                    bounds=([1e-3, 1e-4], [1e3, 1e4]),
                    max_nfev=1000,
                )
                pred = f_ml_fixed(x_data, res.x)
                rss = float(np.sum((pred - log_y) ** 2))
                if rss < best_ml_cost:
                    best_ml_cost = rss
                    best_ml = (float(res.x[0]), float(res.x[1]), float(alpha_cand))
            except Exception:
                continue
    # Refine alpha locally around best_ml[2] in steps of 0.01
    a_center = best_ml[2]
    for alpha_cand in np.linspace(max(0.10, a_center - 0.06), min(0.98, a_center + 0.06), 13):
        def f_ml_fixed(x, p):
            val = p[0] * mittag_leffler_exact(p[1] * x, alpha_cand)
            return np.log(np.maximum(val, 1e-15))
        try:
            res = least_squares(
                lambda p: f_ml_fixed(x_data, p) - log_y,
                [best_ml[0], best_ml[1]],
                bounds=([1e-3, 1e-4], [1e3, 1e4]),
                max_nfev=1000,
            )
            pred = f_ml_fixed(x_data, res.x)
            rss = float(np.sum((pred - log_y) ** 2))
            if rss < best_ml_cost:
                best_ml_cost = rss
                best_ml = (float(res.x[0]), float(res.x[1]), float(alpha_cand))
        except Exception:
            continue

    r2_ml = 1.0 - best_ml_cost / ss_tot
    rmse_ml = math.sqrt(best_ml_cost / n_pts)
    aic_ml = n_pts * math.log(max(best_ml_cost / n_pts, 1e-30)) + 2 * 4
    bic_ml = n_pts * math.log(max(best_ml_cost / n_pts, 1e-30)) + 4 * math.log(n_pts)
    res_ml = {
        "params": [round(v, 6) for v in best_ml],
        "k_params": 3,
        "R2": round(r2_ml, 4),
        "RMSE": round(rmse_ml, 4),
        "AIC": round(aic_ml, 2),
        "BIC": round(bic_ml, 2),
    }

    return {
        "n_bins_valid": n_pts,
        "Pure_Exp": res_exp,
        "TALE_Clipped": res_tale,
        "Simple_PowerLaw": res_pl,
        "Stretched_Exp": res_se,
        "Log_Decay": res_log,
        "ML_Exact": res_ml,
    }


def summarize_quantiles(arr, name):
    qs = np.percentile(arr, [10, 50, 90, 95, 99, 99.9, 100])
    pct_gt_100 = float(np.mean(arr > 100.0) * 100.0)
    pct_gt_1000 = float(np.mean(arr > 1000.0) * 100.0)
    return {
        "name": name,
        "p10": round(float(qs[0]), 4),
        "p50": round(float(qs[1]), 4),
        "p90": round(float(qs[2]), 4),
        "p95": round(float(qs[3]), 4),
        "p99": round(float(qs[4]), 4),
        "p99_9": round(float(qs[5]), 4),
        "max": round(float(qs[6]), 4),
        "pct_gt_100": round(pct_gt_100, 3),
        "pct_gt_1000": round(pct_gt_1000, 3),
    }


def run_e5_e6_on_dataset(ds_name, sequences, num_items):
    # Original manuscript selected hyperparams for exact comparison
    ORIG_CFG = {
        "MovieLens-1M":  (0.50, 0.85, 0.20, 0.65, 4.5, 4.0, 250.0, 0.08, [1.0, 7.0], [0.16, 0.20]),
        "KuaiRec":       (0.55, 0.75, 0.20, 0.22, 4.5, 4.0, 250.0, 0.08, [1.0, 7.0], [0.16, 0.20]),
        "Amazon_Toys":   (0.65, 0.45, 0.12, 0.65, 3.2, 3.0, 280.0, 0.12, [7.0, 30.0], [0.15, 0.12]),
        "Amazon_Beauty": (0.50, 0.65, 0.12, 0.65, 3.2, 3.0, 280.0, 0.12, [7.0, 30.0], [0.15, 0.12]),
        "Amazon_Sports": (0.65, 0.40, 0.12, 0.65, 3.2, 3.0, 280.0, 0.12, [7.0, 30.0], [0.15, 0.12]),
    }
    alpha, pi_f, beta_loc, dir_mix, tau_pos_tr, tau_pos_pair, l2_base, pop_gam, periods, betas = ORIG_CFG[ds_name]

    feats_noleak = build_cf_features(sequences, num_items, W=15, H=35, use_target_tnow=False)
    feats_leak = build_cf_features(sequences, num_items, W=15, H=35, use_target_tnow=True)
    tau0 = feats_noleak["tau0"]
    tau_prof = 3.0 * tau0
    tau_pair = 2.0 * tau0

    # E5-2: Tau & x = Delta_t / tau distribution
    tau_stats = {
        "tau0_days": tau0,
        "tau0_minutes": tau0 * 1440.0,
        "tau_prof_days": tau_prof,
        "tau_pair_days": tau_pair,
        "x_prof_tr": summarize_quantiles(feats_noleak["prof_dt_tr"] / tau_prof, "prof_dt_tr / 3*tau0"),
        "x_prof_te_noleak": summarize_quantiles(feats_noleak["prof_dt_te"] / tau_prof, "prof_dt_te(last_hist) / 3*tau0"),
        "x_prof_te_leak": summarize_quantiles(feats_leak["prof_dt_te"] / tau_prof, "prof_dt_te(target_ts) / 3*tau0"),
        "x_pair": summarize_quantiles(feats_noleak["pair_dt"] / tau_pair, "pair_dt / 2*tau0"),
    }

    # Evaluate 4 regimes for FracOsc-Rec + w/o Fractional + TALE-Exp under same hyperparams
    def eval_regime(feats, ml_fn, label):
        pos_tr = np.exp(-feats["prof_dj_tr"] / tau_pos_tr)
        pos_te = np.exp(-(feats["prof_dj_te"] - 1.0) / tau_pos_tr)
        pos_sh = np.exp(-(feats["prof_dj_te"] - 1.0) / 1.6)
        pos_pair = np.exp(-feats["pair_dj"] / tau_pos_pair)

        osc_te = damped_osc_factor(feats["prof_dt_te"], periods, betas, kappa=2.5)
        osc_pair = damped_osc_factor(feats["pair_dt"], periods, betas, kappa=2.5)

        exp_tr = np.exp(-feats["prof_dt_tr"] / tau_prof)
        exp_te = np.exp(-feats["prof_dt_te"] / tau_prof)
        exp_pair = np.exp(-feats["pair_dt"] / tau_pair)

        ml_tr = ml_fn(feats["prof_dt_tr"] / tau_prof, alpha)
        ml_te = ml_fn(feats["prof_dt_te"] / tau_prof, alpha)
        ml_pair = ml_fn(feats["pair_dt"] / tau_pair, alpha)

        v_tr = (1.0 - pi_f) * exp_tr + pi_f * ml_tr
        v_te = (1.0 - pi_f) * exp_te + pi_f * ml_te
        v_pair = (1.0 - pi_f) * exp_pair + pi_f * ml_pair

        # FracOsc Full
        P_ml, t_ml = invert_gram_fast(v_tr * pos_tr, feats, l2_base)
        sum_full, uv_full = eval_cf_batched(
            P_ml, t_ml, v_te * osc_te * pos_te, v_pair * osc_pair * pos_pair,
            feats, d_mix=dir_mix, p_gam=pop_gam, w_te_short=v_te * osc_te * pos_sh, b_loc=beta_loc,
        )
        del P_ml; gc.collect()

        # Fair w/o Fractional (WITH SAME beta_loc!)
        P_exp, t_exp = invert_gram_fast(exp_tr * pos_tr, feats, l2_base)
        sum_wof, uv_wof = eval_cf_batched(
            P_exp, t_exp, exp_te * osc_te * pos_te, exp_pair * osc_pair * pos_pair,
            feats, d_mix=dir_mix, p_gam=pop_gam, w_te_short=exp_te * osc_te * pos_sh, b_loc=beta_loc,
        )
        del P_exp; gc.collect()

        # TALE-Exp baseline under same t_now
        base_dmix = 0.65 if ds_name != "KuaiRec" else 0.25
        e_tr = np.maximum(exp_tr, 0.05) * pos_tr
        e_te = np.maximum(exp_te, 0.05) * pos_te
        e_pair = np.maximum(exp_pair, 0.05) * pos_pair
        P_t, t_t = invert_gram_fast(e_tr, feats, l2_base)
        sum_tale, uv_tale = eval_cf_batched(
            P_t, t_t, e_te, e_pair, feats, d_mix=base_dmix, p_gam=pop_gam * 0.5,
        )
        del P_t; gc.collect()

        return {
            "label": label,
            "FracOsc_Full": sum_full,
            "wo_Fractional_fair_bloc": sum_wof,
            "TALE_Exp": sum_tale,
            "uv_full": uv_full,
            "uv_wof": uv_wof,
            "uv_tale": uv_tale,
        }

    r_leak_old = eval_regime(feats_leak, mittag_leffler_quad24_old, "Leaky_tnow_OldQuad24")
    r_leak_exact = eval_regime(feats_leak, mittag_leffler_exact, "Leaky_tnow_ExactML")
    r_noleak_old = eval_regime(feats_noleak, mittag_leffler_quad24_old, "NoLeak_tnow_OldQuad24")
    r_noleak_exact = eval_regime(feats_noleak, mittag_leffler_exact, "NoLeak_tnow_ExactML")

    # Statistical comparisons (NDCG@10)
    stats = {
        "quad_fix_under_leak_N10": paired_stat_test(r_leak_exact["uv_full"]["NDCG@10"], r_leak_old["uv_full"]["NDCG@10"]),
        "quad_fix_under_noleak_N10": paired_stat_test(r_noleak_exact["uv_full"]["NDCG@10"], r_noleak_old["uv_full"]["NDCG@10"]),
        "leak_impact_exact_N10": paired_stat_test(r_leak_exact["uv_full"]["NDCG@10"], r_noleak_exact["uv_full"]["NDCG@10"]),
        "noleak_exact_vs_woFrac_fair_N10": paired_stat_test(r_noleak_exact["uv_full"]["NDCG@10"], r_noleak_exact["uv_wof"]["NDCG@10"]),
        "noleak_exact_vs_TALE_Exp_N10": paired_stat_test(r_noleak_exact["uv_full"]["NDCG@10"], r_noleak_exact["uv_tale"]["NDCG@10"]),
    }

    def strip_uv(r):
        return {k: v for k, v in r.items() if not k.startswith("uv_")}

    return {
        "tau_distribution": tau_stats,
        "regimes": {
            "Leaky_OldQuad24": strip_uv(r_leak_old),
            "Leaky_ExactML": strip_uv(r_leak_exact),
            "NoLeak_OldQuad24": strip_uv(r_noleak_old),
            "NoLeak_ExactML": strip_uv(r_noleak_exact),
        },
        "stats_NDCG10": stats,
    }


def main():
    t_start = time.time()
    out = {}
    out["e5_quadrature_audit"] = run_e5_quadrature_audit()
    out["table1_refit"] = {}
    out["e5_tau_and_e6_leakage"] = {}

    for ds_name in DATASET_PATHS.keys():
        print("\n" + "=" * 72)
        print(f"DATASET: {ds_name}")
        print("=" * 72)
        seqs, n_u, n_i = load_dataset(ds_name)
        print(f"  Loaded {n_u} users, {n_i} items, {sum(len(s) for s in seqs)} interactions")

        # 1. Table 1 Refit
        t1 = refit_table1_dataset(ds_name, seqs)
        out["table1_refit"][ds_name] = t1
        print("  [Table 1 Refit — R^2 / AIC / BIC]:")
        for m in ("Pure_Exp", "TALE_Clipped", "Simple_PowerLaw", "Stretched_Exp", "Log_Decay", "ML_Exact"):
            d = t1[m]
            print(f"    {m:16s} | R2={d['R2']:7.4f} | RMSE={d['RMSE']:6.4f} | AIC={d['AIC']:8.2f} | BIC={d['BIC']:8.2f} | params={d['params']}")

        # 2. E5 Tau Dist + E6 Leakage/Quadrature Audit
        e56 = run_e5_e6_on_dataset(ds_name, seqs, n_i)
        out["e5_tau_and_e6_leakage"][ds_name] = e56
        ts = e56["tau_distribution"]
        print(f"  [E5 Tau & x=dt/tau]: tau0={ts['tau0_days']:.5f} d ({ts['tau0_minutes']:.2f} min), tau_prof={ts['tau_prof_days']:.5f} d")
        for key in ("x_prof_tr", "x_prof_te_noleak", "x_prof_te_leak", "x_pair"):
            q = ts[key]
            print(f"    {q['name']:30s} | p50={q['p50']:8.2f} | p90={q['p90']:9.2f} | p99={q['p99']:10.2f} | max={q['max']:11.1f} | >100:{q['pct_gt_100']:5.1f}% | >1000:{q['pct_gt_1000']:5.1f}%")

        print("  [E6 Leakage & Quadrature Impact — NDCG@10 / Recall@10]:")
        for rk, rv in e56["regimes"].items():
            f = rv["FracOsc_Full"]
            w = rv["wo_Fractional_fair_bloc"]
            t = rv["TALE_Exp"]
            print(f"    {rk:18s} | Full N@10={f['NDCG@10']:6.3f} (R@10={f['Recall@10']:6.3f}) | woFrac(fair)={w['NDCG@10']:6.3f} | TALE-Exp={t['NDCG@10']:6.3f}")
        st = e56["stats_NDCG10"]
        print(
            f"  [Stats N@10]: QuadFix(NoLeak) diff={st['quad_fix_under_noleak_N10']['abs_diff']:+.4f} (p_W={st['quad_fix_under_noleak_N10']['p_wilcoxon']:.2e}) | "
            f"LeakImpact(Exact) diff={st['leak_impact_exact_N10']['abs_diff']:+.4f} (p_W={st['leak_impact_exact_N10']['p_wilcoxon']:.2e}) | "
            f"NoLeak Exact vs woFrac(fair) diff={st['noleak_exact_vs_woFrac_fair_N10']['abs_diff']:+.4f} (p_W={st['noleak_exact_vs_woFrac_fair_N10']['p_wilcoxon']:.2e})"
        )

    out_path = os.path.join(P0_RES_DIR, "e5_e6_table1_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nDONE in {time.time() - t_start:.1f}s! Saved to {out_path}")


if __name__ == "__main__":
    main()
