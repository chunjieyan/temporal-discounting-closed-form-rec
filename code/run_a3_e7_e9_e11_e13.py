import os
import gc
import sys
import time
import json
import math
import platform
import tracemalloc
import numpy as np
import scipy.sparse as sp
from scipy.linalg import lapack
from scipy.optimize import least_squares
import torch

from core import (
    P0_RES_DIR,
    ALL_DATASET_PATHS,
    FINE_TS_DATASETS,
    eval_temporal_kernel,
    mittag_leffler_exact,
    load_dataset,
    paired_stat_test,
    holm_correction,
    _csr_to_torch_gpu,
)
from run_e1_closed_form import compute_causal_trend_counts, run_slist_official
from run_a2_tale_kernels_complete import run_tale_kernel_unified, preextract_tale_pairs


# ============================================================================
# PART 1: E13 Redesigned Empirical Analysis (Predictive Lift + Null Models)
# ============================================================================
def run_e13_empirical_analysis(datasets):
    print("\n" + "=" * 76)
    print("E13: REDESIGNED EMPIRICAL ANALYSIS (Predictive Transition Lift + Null Models)")
    print("=" * 76, flush=True)
    out = {}
    rng = np.random.default_rng(42)

    for ds_name in datasets:
        seqs, n_u, n_i = load_dataset(ds_name)
        is_amazon = "Amazon" in ds_name
        min_day = 1.0 if is_amazon else 1e-2
        bins = np.logspace(np.log10(min_day), np.log10(1000.0), 26)
        bin_centers = np.sqrt(bins[:-1] * bins[1:])

        # Build empirical next-step co-occurrence graph from training prefixes (strictly seq[:-1])
        # For any pair (i_k, i_l) at lag dt = t_l - t_k, define predictive relevance:
        #   - Repeat indicator: 1 if i_k == i_l
        #   - Next-step neighbor indicator: 1 if (i_k, i_l) are adjacent items in OTHER users' sequences (global transition lift)
        # We compute global item-item PMI/co-occurrence in adjacent steps (lag=1) across users
        adj_pairs = set()
        item_freq = np.zeros(n_i, dtype=np.float64)
        total_events = 0
        for s in seqs:
            its = [x[1] for x in s[:-1]]
            for it in its:
                item_freq[it] += 1.0
                total_events += 1
            for k in range(len(its) - 1):
                adj_pairs.add((its[k], its[k + 1]))
                adj_pairs.add((its[k + 1], its[k]))

        # For each user's final target interaction (i_target, t_target) vs historical items (i_k, t_k)
        # Compute predictive hit lift as a function of lag dt = t_target - t_k:
        #   relevance(i_k, i_target) = 1 if (i_k == i_target or (i_k, i_target) in adj_pairs) else 0
        # Normalized by random-item baseline relevance (estimated from random pairs)
        bin_rel_sum = np.zeros(25, dtype=np.float64)
        bin_cnt = np.zeros(25, dtype=np.float64)
        bin_rep_sum = np.zeros(25, dtype=np.float64)

        # Also collect raw pairwise lags for 1-day and 7-day peak null-model tests
        obs_lags_1d = []
        obs_lags_7d = []
        user_ts_list = []

        for s in seqs:
            # Sample up to 3 targets per user (last 3 steps) for high statistical power
            L = len(s)
            ts = np.array([x[0] for x in s], dtype=np.float64) / 86400.0
            its = np.array([x[1] for x in s], dtype=np.int32)
            user_ts_list.append(ts[-40:])
            for tgt_pos in range(max(1, L - 3), L):
                t_tgt = ts[tgt_pos]
                it_tgt = int(its[tgt_pos])
                st = max(0, tgt_pos - 40)
                dts = t_tgt - ts[st:tgt_pos]
                hist_its = its[st:tgt_pos]
                b_idx = np.searchsorted(bins, dts, side="right") - 1
                valid = (b_idx >= 0) & (b_idx < 25)
                for k_i in np.where(valid)[0]:
                    bi = b_idx[k_i]
                    ik = int(hist_its[k_i])
                    is_rep = 1.0 if ik == it_tgt else 0.0
                    is_rel = 1.0 if (ik == it_tgt or (ik, it_tgt) in adj_pairs) else 0.0
                    bin_cnt[bi] += 1.0
                    bin_rel_sum[bi] += is_rel
                    bin_rep_sum[bi] += is_rep

        # Baseline random pair relevance rate (20,000 random pairs drawn from empirical item distribution)
        p_item = item_freq / max(total_events, 1.0)
        r_a = rng.choice(n_i, size=20000, p=p_item)
        r_b = rng.choice(n_i, size=20000, p=p_item)
        base_rel = float(np.mean([(a == b or (int(a), int(b)) in adj_pairs) for a, b in zip(r_a, r_b)]))
        base_rel = max(base_rel, 1e-6)

        valid_b = bin_cnt >= 30
        x_data = bin_centers[valid_b]
        # Excess predictive lift = max(P(rel | dt) / P_rand - 1, 0) normalized to [0, 1]
        lift_raw = (bin_rel_sum[valid_b] / bin_cnt[valid_b]) / base_rel
        excess = np.maximum(lift_raw - 1.0, 1e-4)
        y_norm = excess / max(excess[0], 1e-6)
        log_y = np.log(np.maximum(y_norm, 1e-6))
        n_pts = len(x_data)
        ss_tot = float(np.sum((log_y - np.mean(log_y)) ** 2)) + 1e-12

        # Fit 6 candidate kernels in log-lift space (multi-start + AIC/BIC)
        def fit_ms(fn, lo, hi, starts):
            best_rss = float("inf")
            best_p = starts[0]
            for p0 in starts:
                p0c = np.clip(p0, np.array(lo) + 1e-8, np.array(hi) - 1e-8)
                try:
                    res = least_squares(lambda p: fn(x_data, p) - log_y, p0c, bounds=(lo, hi), max_nfev=3000)
                    rss = float(np.sum((fn(x_data, res.x) - log_y) ** 2))
                    if rss < best_rss:
                        best_rss, best_p = rss, res.x.tolist()
                except Exception:
                    continue
            r2 = 1.0 - best_rss / ss_tot
            k = len(lo)
            aic = n_pts * math.log(max(best_rss / n_pts, 1e-30)) + 2 * (k + 1)
            bic = n_pts * math.log(max(best_rss / n_pts, 1e-30)) + (k + 1) * math.log(n_pts)
            return {"R2": round(r2, 4), "AIC": round(aic, 2), "BIC": round(bic, 2), "params": [round(float(v), 5) for v in best_p]}

        f_exp = lambda x, p: np.log(np.maximum(p[0] * np.exp(-p[1] * x), 1e-12))
        r_exp = fit_ms(f_exp, [1e-3, 1e-6], [100.0, 100.0], [[1.0, 0.05], [0.5, 0.005], [2.0, 0.5]])
        f_tale = lambda x, p: np.log(np.maximum(np.maximum(p[0] * np.exp(-p[1] * x), p[2]), 1e-12))
        pe = r_exp["params"]
        r_tale = fit_ms(f_tale, [1e-3, 1e-6, 1e-9], [100.0, 100.0, 0.99], [[pe[0], pe[1], 1e-8], [1.0, 0.1, 0.05], [1.0, 1.0, 0.1]])
        f_pl = lambda x, p: np.log(np.maximum(p[0] * np.power(1.0 + p[1] * x, -p[2]), 1e-12))
        r_pl = fit_ms(f_pl, [1e-3, 1e-4, 0.02], [100.0, 1e4, 5.0], [[1.0, 1.0, 0.5], [1.0, 10.0, 0.3], [1.0, 0.1, 0.8]])
        f_se = lambda x, p: np.log(np.maximum(p[0] * np.exp(-np.power(p[1] * x, p[2])), 1e-12))
        r_se = fit_ms(f_se, [1e-3, 1e-5, 0.05], [100.0, 1e4, 1.5], [[1.0, 0.5, 0.3], [2.0, 5.0, 0.2], [1.0, 0.05, 0.5]])
        f_lg = lambda x, p: np.log(np.maximum(p[0] * np.power(1.0 + np.log1p(p[1] * x), -p[2]), 1e-12))
        r_lg = fit_ms(f_lg, [1e-3, 1e-4, 0.05], [100.0, 1e4, 15.0], [[1.0, 1.0, 1.5], [1.0, 10.0, 2.0], [1.0, 0.1, 3.0]])

        best_ml_rss, best_ml_p = float("inf"), [1.0, 1.0, 0.5]
        for a_c in (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90):
            f_ml = lambda x, p: np.log(np.maximum(p[0] * mittag_leffler_exact(p[1] * x, a_c), 1e-12))
            for p0 in ([1.0, 0.5], [1.0, 5.0], [1.0, 0.05]):
                try:
                    res = least_squares(lambda p: f_ml(x_data, p) - log_y, p0, bounds=([1e-3, 1e-4], [100.0, 1e4]), max_nfev=800)
                    rss = float(np.sum((f_ml(x_data, res.x) - log_y) ** 2))
                    if rss < best_ml_rss:
                        best_ml_rss = rss
                        best_ml_p = [float(res.x[0]), float(res.x[1]), a_c]
                except Exception:
                    continue
        r_ml = {
            "R2": round(1.0 - best_ml_rss / ss_tot, 4),
            "AIC": round(n_pts * math.log(max(best_ml_rss / n_pts, 1e-30)) + 8, 2),
            "BIC": round(n_pts * math.log(max(best_ml_rss / n_pts, 1e-30)) + 4 * math.log(n_pts), 2),
            "params": [round(v, 5) for v in best_ml_p],
        }

        # Null-model significance tests for 1-day (fine-ts) and 7-day peaks
        # Sample up to 3,000 users for fast 200-permutation Monte Carlo null test
        sample_u = user_ts_list if len(user_ts_list) <= 3000 else [user_ts_list[i] for i in rng.choice(len(user_ts_list), 3000, replace=False)]

        def peak_ratio(ts_seqs, target_day, half_w):
            # Ratio of count in [target_day - half_w, target_day + half_w] to flanking shoulders
            in_pk = 0
            in_fl = 0
            for arr in ts_seqs:
                if len(arr) < 2:
                    continue
                dm = arr[:, None] - arr[None, :]
                ti, tj = np.tril_indices(len(arr), k=-1)
                lg = dm[ti, tj]
                in_pk += int(np.sum((lg >= target_day - half_w) & (lg <= target_day + half_w)))
                fl1 = (lg >= target_day - 3 * half_w) & (lg < target_day - half_w)
                fl2 = (lg > target_day + half_w) & (lg <= target_day + 3 * half_w)
                in_fl += int(np.sum(fl1 | fl2))
            # Expected density ratio = (in_pk / (2*half_w)) / (in_fl / (4*half_w)) = 2 * in_pk / in_fl
            return (2.0 * in_pk) / max(in_fl, 1)

        n_perm = 100
        null_tests = {}
        # 1-day peak test (on fine-timestamp datasets only; on Amazon day-level 1d is degenerate)
        if not is_amazon:
            obs_1d = peak_ratio(sample_u, 1.0, 0.125)  # +/- 3 hours around 24h
            shuf_1d = []
            for _ in range(n_perm):
                perm_seqs = []
                for arr in sample_u:
                    if len(arr) < 3:
                        perm_seqs.append(arr)
                        continue
                    g = np.diff(arr)
                    rng.shuffle(g)
                    perm_seqs.append(np.concatenate([[arr[0]], arr[0] + np.cumsum(g)]))
                shuf_1d.append(peak_ratio(perm_seqs, 1.0, 0.125))
            p_1d = float((np.sum(np.array(shuf_1d) >= obs_1d) + 1) / (n_perm + 1))
            null_tests["1d_peak_vs_gap_shuffle"] = {
                "obs_ratio": round(obs_1d, 3),
                "null_mean": round(float(np.mean(shuf_1d)), 3),
                "null_p95": round(float(np.percentile(shuf_1d, 95)), 3),
                "p_emp": round(p_1d, 4),
            }

        # 7-day peak test: BOTH gap-shuffle null AND day-of-week-preserving null!
        hw7 = 0.5 if is_amazon else 0.25
        obs_7d = peak_ratio(sample_u, 7.0, hw7)
        shuf_7d = []
        dow_7d = []
        # Pool day-of-week empirical timestamps for DOW-preserving null
        all_days_int = np.concatenate([np.floor(a).astype(np.int64) for a in sample_u])
        dow_pool = {d: all_days_int[all_days_int % 7 == d] for d in range(7)}
        for _ in range(n_perm):
            # Null 1: gap shuffle
            p1 = []
            # Null 2: preserve each interaction's exact day-of-week (mod 7) & fractional time-of-day,
            # but randomly shift its week index by {-1, 0, +1} weeks uniformly? No: resample week offset
            # independently for each interaction from user's own week span while keeping EXACT day-of-week!
            p2 = []
            for arr in sample_u:
                if len(arr) < 3:
                    p1.append(arr)
                    p2.append(arr)
                    continue
                g = np.diff(arr)
                rng.shuffle(g)
                p1.append(np.concatenate([[arr[0]], arr[0] + np.cumsum(g)]))

                # DOW-preserving null: keep (arr % 7), randomize week number across user's own weeks
                weeks = np.floor(arr / 7.0)
                rem = arr - 7.0 * weeks
                w_perm = weeks.copy()
                rng.shuffle(w_perm)
                p2.append(np.sort(7.0 * w_perm + rem))
            shuf_7d.append(peak_ratio(p1, 7.0, hw7))
            dow_7d.append(peak_ratio(p2, 7.0, hw7))

        null_tests["7d_peak_vs_gap_shuffle"] = {
            "obs_ratio": round(obs_7d, 3),
            "null_mean": round(float(np.mean(shuf_7d)), 3),
            "null_p95": round(float(np.percentile(shuf_7d, 95)), 3),
            "p_emp": round(float((np.sum(np.array(shuf_7d) >= obs_7d) + 1) / (n_perm + 1)), 4),
        }
        null_tests["7d_peak_vs_dow_preserving"] = {
            "obs_ratio": round(obs_7d, 3),
            "null_mean": round(float(np.mean(dow_7d)), 3),
            "null_p95": round(float(np.percentile(dow_7d, 95)), 3),
            "p_emp": round(float((np.sum(np.array(dow_7d) >= obs_7d) + 1) / (n_perm + 1)), 4),
        }

        out[ds_name] = {
            "n_bins_valid": n_pts,
            "base_random_rel_rate": round(base_rel, 6),
            "x_bins": [round(float(v), 4) for v in x_data],
            "predictive_lift": [round(float(v), 4) for v in lift_raw],
            "repeat_rate_by_bin": [round(float(v), 5) for v in (bin_rep_sum[valid_b] / bin_cnt[valid_b])],
            "fits_log_excess_lift": {
                "Pure_Exp": r_exp,
                "TALE_Clipped": r_tale,
                "Simple_PowerLaw": r_pl,
                "Stretched_Exp": r_se,
                "Log_Decay": r_lg,
                "ML_Exact": r_ml,
            },
            "null_model_peak_tests": null_tests,
        }
        print(
            f"  {ds_name:15s} | Lift R2: Exp={r_exp['R2']:.3f}, TALE={r_tale['R2']:.3f}, PL={r_pl['R2']:.3f}, "
            f"SE={r_se['R2']:.3f}, Log={r_lg['R2']:.3f}, ML={r_ml['R2']:.3f} | "
            f"7d obs={obs_7d:.2f} vs GapShuf={null_tests['7d_peak_vs_gap_shuffle']['null_mean']:.2f} (p={null_tests['7d_peak_vs_gap_shuffle']['p_emp']}) "
            f"vs DOW-Null={null_tests['7d_peak_vs_dow_preserving']['null_mean']:.2f} (p={null_tests['7d_peak_vs_dow_preserving']['p_emp']})",
            flush=True,
        )
        if not is_amazon:
            nt1 = null_tests["1d_peak_vs_gap_shuffle"]
            print(f"    -> 1d peak: obs={nt1['obs_ratio']:.2f} vs GapShuf={nt1['null_mean']:.2f} (p={nt1['p_emp']})", flush=True)
    return out


# ============================================================================
# PART 2: E7(a) Global Temporal Split (Zero LOO Time Leakage, Ji et al. TOIS'23)
# ============================================================================
def build_global_temporal_split(sequences, train_frac=0.90):
    """
    Splits globally at wall-clock timestamp T_cut (90th percentile of all interactions).
    For every user with >= 2 interactions <= T_cut AND >= 1 interaction > T_cut:
      - History = interactions with t <= T_cut
      - Target  = FIRST interaction with t > T_cut
    Strictly eliminates future-user leave-one-out time leakage!
    """
    all_ts = np.concatenate([[x[0] for x in s] for s in sequences])
    t_cut = float(np.percentile(all_ts, train_frac * 100.0))
    split_seqs = []
    for s in sequences:
        hist = [x for x in s if x[0] <= t_cut]
        fut = [x for x in s if x[0] > t_cut]
        if len(hist) >= 2 and len(fut) >= 1:
            split_seqs.append(hist + [fut[0]])
    return split_seqs, t_cut


def run_e7_global_temporal_split(datasets, route_a_res):
    print("\n" + "=" * 76)
    print("E7(a): GLOBAL TEMPORAL SPLIT ROBUSTNESS (90% Global Time Cutoff, Zero LOO Leakage)")
    print("=" * 76, flush=True)
    out = {}
    for ds_name in datasets:
        if ds_name not in route_a_res:
            continue
        seqs, n_u, n_i = load_dataset(ds_name)
        gt_seqs, t_cut = build_global_temporal_split(seqs, train_frac=0.90)
        if len(gt_seqs) < 200:
            print(f"  [Skip {ds_name}] Too few global-split users ({len(gt_seqs)})")
            continue
        base_cfg = route_a_res[ds_name]["base_tale_cfg"]
        reg, beta, tau_inf, win_days = base_cfg["reg_weight"], base_cfg["beta"], base_cfg["tau_inf"], base_cfg["window_days"]
        tc_gt = compute_causal_trend_counts(gt_seqs, window_days=win_days)
        pre_gt = preextract_tale_pairs(gt_seqs, 50, tc_gt)
        eval_unm = ds_name in ("KuaiRec", "Foursquare-TKY", "Gowalla")

        print(f"\n  [{ds_name}] Global-Split Test Users = {len(gt_seqs):,} / {n_u:,} ({100*len(gt_seqs)/n_u:.1f}%)", flush=True)
        ds_m, ds_u, uv_m, uv_u = {}, {}, {}, {}
        # SLIST baseline on global split
        s_sl, _ = run_slist_official(gt_seqs, n_i, reg_weight=reg, tau_pos=4.0, alpha_mix=0.7)
        ds_m["SLIST_Official"] = s_sl
        print(f"    SLIST_Official  | Masked N@10={s_sl['NDCG@10']:6.3f} (R@10={s_sl['Recall@10']:6.3f})", flush=True)

        for kn in ("Pure_Exp", "TALE_Clipped", "Simple_PowerLaw", "Stretched_Exp", "Log_Decay", "ML_Exact"):
            kc = route_a_res[ds_name]["masked_results"][kn]["best_cfg"]
            mm, uvm, mu, uvu = run_tale_kernel_unified(
                gt_seqs, n_i, 50, reg, kc["tau_train"], kn, kc["param"], beta, tau_inf, tc_gt, eval_unmasked=eval_unm, pre=pre_gt
            )
            ds_m[kn] = mm
            uv_m[kn] = uvm
            if eval_unm:
                kc_u = route_a_res[ds_name]["unmasked_results"][kn]["best_cfg"]
                if kc_u != kc:
                    _, _, mu, uvu = run_tale_kernel_unified(
                        gt_seqs, n_i, 50, reg, kc_u["tau_train"], kn, kc_u["param"], beta, tau_inf, tc_gt, eval_unmasked=True, pre=pre_gt
                    )
                ds_u[kn] = mu
                uv_u[kn] = uvu
                print(f"    TALE+{kn:11s} | Masked N@10={mm['NDCG@10']:6.3f} | Unmasked N@10={mu['NDCG@10']:6.3f}", flush=True)
            else:
                print(f"    TALE+{kn:11s} | Masked N@10={mm['NDCG@10']:6.3f} (R@10={mm['Recall@10']:6.3f})", flush=True)

        st_m = {k: paired_stat_test(uv_m["ML_Exact"]["NDCG@10"], uv_m[k]["NDCG@10"]) for k in ("Pure_Exp", "TALE_Clipped", "Simple_PowerLaw", "Stretched_Exp", "Log_Decay")}
        p_h = holm_correction({k: v["p_wilcoxon"] for k, v in st_m.items()})
        for k in st_m:
            st_m[k]["p_wilcoxon_holm"] = p_h[k]
        st_u = None
        if eval_unm:
            st_u = {k: paired_stat_test(uv_u["ML_Exact"]["NDCG@10"], uv_u[k]["NDCG@10"]) for k in ("Pure_Exp", "TALE_Clipped", "Simple_PowerLaw", "Stretched_Exp", "Log_Decay")}
            p_hu = holm_correction({k: v["p_wilcoxon"] for k, v in st_u.items()})
            for k in st_u:
                st_u[k]["p_wilcoxon_holm"] = p_hu[k]
        out[ds_name] = {
            "n_test_users": len(gt_seqs),
            "masked": ds_m,
            "unmasked": ds_u if eval_unm else None,
            "stats_ML_vs_rivals_masked": st_m,
            "stats_ML_vs_rivals_unmasked": st_u,
        }
    return out


# ============================================================================
# PART 3: E9 Stratified Mechanism Analysis (Gap / Length / Popularity / Repeat)
# ============================================================================
def run_e9_stratified_analysis(datasets, route_a_res):
    print("\n" + "=" * 76)
    print("E9: STRATIFIED MECHANISM ANALYSIS (Time Gap / Seq Length / Popularity / Repeat)")
    print("=" * 76, flush=True)
    out = {}
    for ds_name in datasets:
        if ds_name not in route_a_res:
            continue
        seqs, n_u, n_i = load_dataset(ds_name)
        base_cfg = route_a_res[ds_name]["base_tale_cfg"]
        reg, beta, tau_inf, win_days = base_cfg["reg_weight"], base_cfg["beta"], base_cfg["tau_inf"], base_cfg["window_days"]
        tc_te = compute_causal_trend_counts(seqs, window_days=win_days)
        pre_te = preextract_tale_pairs(seqs, 50, tc_te)
        eval_unm = ds_name in ("Foursquare-TKY", "Gowalla")

        # Compute per-user stratification features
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

        # Run 5 key kernels once on test to get exact per-user NDCG@10 vectors
        uv = {}
        uv_unm = {}
        for kn in ("Pure_Exp", "TALE_Clipped", "Simple_PowerLaw", "Stretched_Exp", "ML_Exact"):
            kc = route_a_res[ds_name]["masked_results"][kn]["best_cfg"]
            _, uvm, _, uvu = run_tale_kernel_unified(
                seqs, n_i, 50, reg, kc["tau_train"], kn, kc["param"], beta, tau_inf, tc_te, eval_unmasked=eval_unm, pre=pre_te
            )
            uv[kn] = uvm["NDCG@10"]
            if eval_unm:
                kc_u = route_a_res[ds_name]["unmasked_results"][kn]["best_cfg"]
                if kc_u != kc:
                    _, _, _, uvu = run_tale_kernel_unified(
                        seqs, n_i, 50, reg, kc_u["tau_train"], kn, kc_u["param"], beta, tau_inf, tc_te, eval_unmasked=True, pre=pre_te
                    )
                uv_unm[kn] = uvu["NDCG@10"]

        def stratify_bins(uv_src, vals, labels, edges):
            res_s = {}
            for b_i, lbl in enumerate(labels):
                lo, hi = edges[b_i], edges[b_i + 1]
                mask = (vals >= lo) & (vals <= hi if b_i == len(labels) - 1 else vals < hi)
                idx = np.where(mask)[0]
                if len(idx) < 20:
                    continue
                entry = {"n_users": int(len(idx))}
                for kn in uv_src:
                    entry[kn] = round(float(np.mean(uv_src[kn][idx])), 4)
                st_t = paired_stat_test(uv_src["ML_Exact"][idx], uv_src["TALE_Clipped"][idx], n_boot=1000)
                st_e = paired_stat_test(uv_src["ML_Exact"][idx], uv_src["Pure_Exp"][idx], n_boot=1000)
                entry["ML_minus_TALE"] = st_t["abs_diff"]
                entry["ML_minus_TALE_ci95"] = st_t["ci95_abs"]
                entry["ML_minus_Exp"] = st_e["abs_diff"]
                entry["ML_minus_Exp_ci95"] = st_e["ci95_abs"]
                res_s[lbl] = entry
            return res_s

        def run_all_strata(uv_src):
            q_g = np.percentile(gaps_d, [0, 25, 50, 75, 100])
            if q_g[1] == 0.0:
                pos = gaps_d[gaps_d > 0]
                p33, p67 = np.percentile(pos, [33.3, 66.7]) if len(pos) > 10 else (1.0, 10.0)
                gap_r = stratify_bins(uv_src, gaps_d, ["Zero_Gap", "Pos_Short", "Pos_Med", "Pos_Long"], [0.0, 1e-9, p33, p67, gaps_d.max() + 1.0])
            else:
                gap_r = stratify_bins(uv_src, gaps_d, ["Q1_Short", "Q2_Med", "Q3_Long", "Q4_VeryLong"], [q_g[0], q_g[1], q_g[2], q_g[3], q_g[4] + 1.0])
            ql = np.percentile(seq_lens, [0, 33.3, 66.7, 100])
            len_r = stratify_bins(uv_src, seq_lens, ["Short", "Medium", "Long"], [ql[0], max(ql[1], ql[0] + 1), max(ql[2], ql[1] + 1), ql[3] + 1])
            qp = np.percentile(tgt_pop, [0, 50, 85, 100])
            pop_r = stratify_bins(uv_src, tgt_pop, ["Long_Tail_50pct", "Mid_35pct", "Head_15pct"], [qp[0], max(qp[1], qp[0] + 1), max(qp[2], qp[1] + 1), qp[3] + 1])
            return {"by_time_gap": gap_r, "by_seq_length": len_r, "by_target_popularity": pop_r}

        ds_entry = run_all_strata(uv)
        if eval_unm:
            ds_entry["unmasked"] = run_all_strata(uv_unm)
            ds_entry["unmasked"]["by_repeat_status"] = stratify_bins(uv_unm, is_rep_tgt, ["Novel_Target", "Repeat_Target"], [0, 1, 2])
        out[ds_name] = ds_entry
        print(f"\n  [{ds_name}] E9 Stratified NDCG@10 (ML_Exact vs TALE_Clipped / Pure_Exp):")
        src_print = ds_entry["unmasked"] if eval_unm else ds_entry
        for grp_name, grp in [("TimeGap", src_print["by_time_gap"]), ("Pop", src_print["by_target_popularity"])]:
            for lbl, d in grp.items():
                print(
                    f"    {grp_name}:{lbl:15s} (n={d['n_users']:5d}) | ML={d['ML_Exact']:6.3f} | "
                    f"ML-TALE={d['ML_minus_TALE']:+.4f} {d['ML_minus_TALE_ci95']} | ML-Exp={d['ML_minus_Exp']:+.4f}",
                    flush=True,
                )
    return out


# ============================================================================
# PART 4: E11 Hardware Audit, Inference Latency & O(|I|^2) Scalability Curve
# ============================================================================
def run_e11_efficiency_scalability():
    print("\n" + "=" * 76)
    print("E11: EFFICIENCY, PEAK MEMORY, INFERENCE LATENCY & SCALABILITY AUDIT")
    print("=" * 76, flush=True)
    hw = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_processor": platform.processor(),
        "cpu_logical_cores": os.cpu_count(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
        "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0.0,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
    }
    print(f"  Hardware: {hw}", flush=True)

    # Controlled catalog-size scalability sweep: |I| in [2000, 5000, 10000, 15000, 20000, 25000]
    rng = np.random.default_rng(42)
    scale_rows = []
    for n_items in (2000, 5000, 10000, 15000, 20000, 25000):
        gram_mb = (n_items * n_items * 4) / (1024 ** 2)
        # Build realistic sparse Gram matrix with density ~ 20/n_items (avg user len 20, 20k users)
        nnz_u = 20000 * 15
        rows = rng.integers(0, 20000, size=nnz_u, dtype=np.int32)
        cols = rng.integers(0, n_items, size=nnz_u, dtype=np.int32)
        vals = rng.random(nnz_u).astype(np.float32)
        X = sp.csr_matrix((vals, (rows, cols)), shape=(20000, n_items), dtype=np.float32)

        # CPU in-place LAPACK spotrf + spotri timing
        t0 = time.time()
        G = (X.T @ X).toarray()
        G[np.arange(n_items), np.arange(n_items)] += np.float32(250.0)
        t_gram = time.time() - t0
        t1 = time.time()
        c_f, _ = lapack.spotrf(G, lower=False, clean=False, overwrite_a=True)
        P, _ = lapack.spotri(c_f, lower=False, overwrite_c=True)
        t_cpu_inv = time.time() - t1

        # Single-user inference latency on CPU (average over 500 users)
        t_inf0 = time.time()
        _ = X[:500] @ P
        cpu_ms_per_user = (time.time() - t_inf0) / 500.0 * 1000.0
        del P, c_f
        gc.collect()

        # GPU Cholesky timing when |I| <= 13000 (fits 4GB VRAM)
        t_gpu_inv = None
        if torch.cuda.is_available() and n_items <= 13000:
            G2 = (X.T @ X).toarray()
            G2[np.arange(n_items), np.arange(n_items)] += np.float32(250.0)
            torch.cuda.synchronize()
            tg0 = time.time()
            Gt = torch.from_numpy(G2).cuda()
            del G2
            Lt = torch.linalg.cholesky(Gt)
            del Gt
            Pt = torch.cholesky_inverse(Lt)
            torch.cuda.synchronize()
            t_gpu_inv = round(time.time() - tg0, 3)
            del Lt, Pt
            torch.cuda.empty_cache()

        row = {
            "num_items": n_items,
            "gram_dense_float32_mb": round(gram_mb, 1),
            "gram_build_sec": round(t_gram, 3),
            "cpu_cholesky_inv_sec": round(t_cpu_inv, 3),
            "gpu_cholesky_inv_sec": t_gpu_inv,
            "cpu_infer_ms_per_user": round(cpu_ms_per_user, 3),
        }
        scale_rows.append(row)
        print(
            f"  |I|={n_items:6d} | Gram RAM={gram_mb:7.1f} MB | CPU Inv={t_cpu_inv:6.2f}s | "
            f"GPU Inv={str(t_gpu_inv):>6s}s | CPU Latency={cpu_ms_per_user:.3f} ms/user",
            flush=True,
        )
    return {"hardware": hw, "scalability_curve": scale_rows}


def main():
    ra_path = os.path.join(P0_RES_DIR, "route_a_tale_8kernels_results.json")
    route_a_res = json.load(open(ra_path, encoding="utf-8")) if os.path.exists(ra_path) else {}
    all_7 = [d for d in ("MovieLens-1M", "KuaiRec", "Amazon_Toys", "Amazon_Beauty", "Amazon_Sports", "Foursquare-TKY", "Gowalla") if os.path.exists(ALL_DATASET_PATHS[d])]

    out = {}
    out["e13_empirical_lift_and_nulls"] = run_e13_empirical_analysis(all_7)
    with open(os.path.join(P0_RES_DIR, "route_a_e7_e9_e11_e13_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    out["e7_global_temporal_split"] = run_e7_global_temporal_split(all_7, route_a_res)
    with open(os.path.join(P0_RES_DIR, "route_a_e7_e9_e11_e13_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    out["e9_stratified_analysis"] = run_e9_stratified_analysis(all_7, route_a_res)
    with open(os.path.join(P0_RES_DIR, "route_a_e7_e9_e11_e13_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    out["e11_efficiency_scalability"] = run_e11_efficiency_scalability()
    with open(os.path.join(P0_RES_DIR, "route_a_e7_e9_e11_e13_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("\nALL E7 + E9 + E11 + E13 COMPLETED AND SAVED!", flush=True)


if __name__ == "__main__":
    main()
