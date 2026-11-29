"""
V4 Stage 2 Controls & Robustness Suite:
  2A. Extended ACT-R BLA d grid [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.2]
      and complete FSQ-TKY & Gowalla hybrid statistical tests (vs ACT-R BLA, Personal-Freq, Personal-Recent, TALE).
  2B. History-length L_max in {50, 100, 200} sensitivity on Foursquare-TKY & Gowalla
      (for TALE+Pure_Exp_9tau, TALE+ML_Exact [Train-Only & Both], plus Personal-Freq & ACT-R BLA).
  2C. Periodic modulation beta grid [0.0, 0.05, 0.15, 0.25, 0.50] (Full_Osc & Envelope_Only)
      checking validation selection when beta=0 is allowed.
  2D. Shuffled_TS control across all three regimes (Train-Only, Inference-Only, Both) on all 7 datasets.
  2E. Target-timestamp (t_now) leakage audit directly inside TALE+ML_Exact (Both) across all 7 datasets
      (and Exact Spline vs Q24 quadrature on ML-1M, KuaiRec, FSQ-TKY, Gowalla).
  2F. Complete 90% Global Temporal Split across all 7 datasets (Unmasked SLIST, 9-tau Pure_Exp,
      TALE+ML_Exact (Both), Personal-Freq, ACT-R BLA, TALE_Both+ACT-R).
  2G. Targeted neural LR check: SASRec across lr in [5e-4, 1e-3, 2e-3] on Amazon_Toys & Foursquare-TKY.
"""
import os
import gc
import time
import json
import math
import numpy as np
import scipy.sparse as sp
import torch

from core import (
    P0_DIR,
    P0_RES_DIR,
    FINE_TS_DATASETS,
    eval_temporal_kernel,
    load_dataset,
    build_val_sequences,
    paired_stat_test,
    holm_correction,
    _csr_to_torch_gpu,
)
from run_e1_closed_form import compute_causal_trend_counts, run_slist_official
from run_a2_tale_kernels_complete import preextract_tale_pairs
from run_v3_part1_experiments import (
    preextract_tale_pairs_with_pos,
    free_gram,
    preextract_inf_data,
    build_X_inf_fast,
)
from v4_helpers import (
    cpu_sym_spd_inverse,
    fit_tale_gram_safe,
    run_tale_kernel_safe,
    fit_tale_components_safe,
    eval_tale_actr_hybrid_safe,
    build_W_dense_fast,
    eval_with_gram_fast,
    eval_with_W_fast,
    prebuild_seen_batches,
)
from run_v3_part2_widened_grid_and_osc import shuffle_user_gaps, get_tau_grids
from run_v3_part2_p03_repeat_baselines import (
    build_actr_log1p_sparse,
    pack_summary,
    score_metrics_from_matrix,
)
from run_a3_e7_e9_e11_e13 import build_global_temporal_split
from run_e1_neural_gpu import SeqDatasetPack, train_and_eval_one_seed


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


def eval_personal_and_actr_trunc(sequences, num_items, d_actr=0.1, delta_days=1.0 / 86400.0, max_history=None):
    """Evaluate Personal-Freq, Personal-Recent, and ACT-R BLA, optionally truncated to last max_history items."""
    n_users = len(sequences)
    pop_cnt = np.zeros(num_items, dtype=np.float64)
    for seq in sequences:
        for _, it in seq[:-1]:
            pop_cnt[it] += 1.0
    pop_top20 = np.argsort(-pop_cnt)[:20].tolist()

    def eval_ranking(get_ranked_fn):
        t0 = time.time()
        r10 = np.zeros(n_users, dtype=np.float64)
        n10 = np.zeros(n_users, dtype=np.float64)
        r20 = np.zeros(n_users, dtype=np.float64)
        n20 = np.zeros(n_users, dtype=np.float64)
        for u, seq in enumerate(sequences):
            tgt = seq[-1][1]
            tr = seq[:-1]
            if max_history is not None and len(tr) > max_history:
                tr = tr[-max_history:]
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
                r20[u] = 100.0
                n20[u] = (1.0 / math.log2(rk + 2.0)) * 100.0
                if rk < 10:
                    r10[u] = 100.0
                    n10[u] = (1.0 / math.log2(rk + 2.0)) * 100.0
        return pack_summary(r10, n10, r20, n20, time.time() - t0)

    def rank_freq(tr):
        cnt, last_t = {}, {}
        for ts, it in tr:
            cnt[it] = cnt.get(it, 0) + 1
            last_t[it] = ts
        return sorted(cnt.keys(), key=lambda it: (cnt[it], last_t[it], pop_cnt[it]), reverse=True)[:20]

    def rank_recent(tr):
        last_t = {}
        for ts, it in tr:
            last_t[it] = ts
        return sorted(last_t.keys(), key=lambda it: (last_t[it], pop_cnt[it]), reverse=True)[:20]

    def rank_actr(tr):
        t_last = tr[-1][0] / 86400.0
        act = {}
        for ts, it in tr:
            dt = max(0.0, t_last - ts / 86400.0) + delta_days
            act[it] = act.get(it, 0.0) + (dt ** (-d_actr))
        return sorted(act.keys(), key=lambda it: (act[it], pop_cnt[it]), reverse=True)[:20]

    return eval_ranking(rank_freq), eval_ranking(rank_recent), eval_ranking(rank_actr)


def build_actr_log1p_sparse_custom(sequences, num_items, d_actr, delta_days=1.0 / 86400.0, max_history=None):
    rows, cols, vals = [], [], []
    for u, seq in enumerate(sequences):
        tr = seq[:-1]
        if max_history is not None and len(tr) > max_history:
            tr = tr[-max_history:]
        t_last = tr[-1][0] / 86400.0
        act = {}
        for ts, it in tr:
            dt = max(0.0, t_last - ts / 86400.0) + delta_days
            act[it] = act.get(it, 0.0) + (dt ** (-d_actr))
        for it, a in act.items():
            rows.append(u)
            cols.append(it)
            vals.append(math.log1p(a))
    return sp.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(len(sequences), num_items),
        dtype=np.float32,
    )


def build_X_inf_custom(sequences, num_items, max_seq_len, kernel_name, tau_q, alpha_q, use_target_tnow=False):
    n_users = len(sequences)
    inf_u, inf_i, inf_w = [], [], []
    tgt_arr = np.zeros(n_users, dtype=np.int32)
    seen_sets = []
    for u, seq in enumerate(sequences):
        tr = seq[:-1]
        tgt_arr[u] = seq[-1][1]
        seen_sets.append(set(x[1] for x in tr))
        if len(tr) > max_seq_len:
            tr = tr[-max_seq_len:]
        m = len(tr)
        ts_tr = np.array([x[0] for x in tr], dtype=np.float64) / 86400.0
        t_ref = (seq[-1][0] / 86400.0) if use_target_tnow else ts_tr[-1]
        dt_q = np.maximum(0.0, t_ref - ts_tr)
        w = eval_temporal_kernel(dt_q, tau_q, kernel_name, alpha_q)
        inf_u.append(np.full(m, u, dtype=np.int32))
        inf_i.append(np.array([x[1] for x in tr], dtype=np.int32))
        inf_w.append(w.astype(np.float32))
    X_inf = sp.csr_matrix(
        (np.concatenate(inf_w), (np.concatenate(inf_u), np.concatenate(inf_i))),
        shape=(n_users, num_items),
        dtype=np.float32,
    )
    return X_inf, tgt_arr, seen_sets


def run_2a_extended_actr_and_hybrids(ra_8k, v4_p1, out, save_fn):
    print("\n" + "=" * 78)
    print("STAGE 2A: Extended ACT-R d-grid + FSQ/Gowalla Hybrid Statistical Tests")
    print("=" * 78, flush=True)
    d_grid = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.2]
    w_grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    res_2a = {}

    for ds_name in ("Foursquare-TKY", "Gowalla"):
        seqs, n_u, n_i = load_dataset(ds_name)
        val_seqs = build_val_sequences(seqs)

        val_d_curve = {}
        test_d_curve = {}
        best_d, best_v = None, -1.0
        for d_val in d_grid:
            _, _, (ac_v, _) = eval_personal_and_actr_trunc(val_seqs, n_i, d_actr=d_val)
            _, _, (ac_t, _) = eval_personal_and_actr_trunc(seqs, n_i, d_actr=d_val)
            val_d_curve[str(d_val)] = ac_v["NDCG@10"]
            test_d_curve[str(d_val)] = ac_t["NDCG@10"]
            if ac_v["NDCG@10"] > best_v:
                best_v = ac_v["NDCG@10"]
                best_d = d_val

        (pf_res, pf_uv), (pr_res, pr_uv), (ac_star_res, ac_star_uv) = eval_personal_and_actr_trunc(seqs, n_i, d_actr=best_d)
        ac_star_res["best_d"] = best_d
        _, _, (ac_01_res, ac_01_uv) = eval_personal_and_actr_trunc(seqs, n_i, d_actr=0.1)

        base_cfg = ra_8k[ds_name]["base_tale_cfg"]
        reg, beta, tau_inf, win_days = base_cfg["reg_weight"], base_cfg["beta"], base_cfg["tau_inf"], base_cfg["window_days"]
        ml_tr_cfg = ra_8k[ds_name]["unmasked_results"]["ML_Exact"]["best_cfg"]
        both_ml_cfg = v4_p1["table9_p01_9tau"][ds_name]["unmasked"]["summary"]["Both"]["ML_Exact"]["cfg"]
        fair_both_ml_cfg = v4_p1.get("table9_mobility_both_fair_tautr", {}).get(ds_name, {}).get("ML_Exact", {}).get("cfg")
        hybrid_specs = [
            ("TALE_ML_TrainOnly", "Train-Only", ml_tr_cfg["tau_train"], ml_tr_cfg["param"], None, None),
            ("TALE_ML_Both", "Both", both_ml_cfg["tau_train"], both_ml_cfg["param"], both_ml_cfg["tau_q"], both_ml_cfg["param"]),
        ]
        if fair_both_ml_cfg is not None:
            hybrid_specs.append(
                ("TALE_ML_FairBoth", "Both", fair_both_ml_cfg["tau_train"], fair_both_ml_cfg["param"], fair_both_ml_cfg["tau_q"], fair_both_ml_cfg["param"])
            )
        tc_val = compute_causal_trend_counts(val_seqs, window_days=win_days)
        tc_te = compute_causal_trend_counts(seqs, window_days=win_days)

        d_evals = {}
        for d_tag, d_use, ac_uv_use in ([("d_star", best_d, ac_star_uv)] + ([("d_0.1", 0.1, ac_01_uv)] if abs(best_d - 0.1) > 1e-9 else [])):
            A_val = build_actr_log1p_sparse(val_seqs, n_i, d_actr=d_use)
            A_te = build_actr_log1p_sparse(seqs, n_i, d_actr=d_use)
            hybrids, tale_uvs = {}, {}
            for rtag, inf_m, t_tr, a_tr, t_inf_r, a_inf_r in hybrid_specs:
                Pv_np, Pv_g, Kv, KTv, Xv, tgt_v, seen_v, _ = fit_tale_components_safe(
                    val_seqs, n_i, reg, t_tr, "ML_Exact", a_tr, beta, tau_inf, tc_val,
                    inf_mode=inf_m, tau_inf_real=t_inf_r, alpha_inf_real=a_inf_r,
                )
                vh = eval_tale_actr_hybrid_safe(Pv_np, Pv_g, Kv, KTv, Xv, A_val, tgt_v, seen_v, w_grid)
                free_gram(Pv_np, Pv_g, Kv, KTv)
                best_w = max(w_grid, key=lambda w: vh[w][0]["NDCG@10"])

                Pt_np, Pt_g, Kt, KTt, Xt, tgt_t, seen_t, ft = fit_tale_components_safe(
                    seqs, n_i, reg, t_tr, "ML_Exact", a_tr, beta, tau_inf, tc_te,
                    inf_mode=inf_m, tau_inf_real=t_inf_r, alpha_inf_real=a_inf_r,
                )
                th = eval_tale_actr_hybrid_safe(Pt_np, Pt_g, Kt, KTt, Xt, A_te, tgt_t, seen_t, [0.0, best_w])
                free_gram(Pt_np, Pt_g, Kt, KTt)

                pure_res, pure_uv = th[0.0]
                hyb_res, hyb_uv = th[best_w]
                hyb_res["best_w_actr"] = best_w
                hyb_res["d_actr"] = d_use
                hyb_res["val_curve"] = {str(w): vh[w][0]["NDCG@10"] for w in w_grid}
                tale_uvs[rtag] = pure_uv
                tale_uvs[f"{rtag}+ACTR"] = hyb_uv
                hybrids[f"{rtag}_pure"] = pure_res
                hybrids[f"{rtag}+ACTR"] = hyb_res

            # Full Holm-corrected stats for both hybrids vs Personal-Freq, ACT-R BLA, Personal-Recent, and pure TALE
            stats = {}
            rivals = {"Personal-Freq": pf_uv, "Personal-Recent": pr_uv, "ACT-R_BLA": ac_uv_use}
            for mtag in [f"{s[0]}+ACTR" for s in hybrid_specs]:
                base_tag = mtag.replace("+ACTR", "")
                stats[mtag] = {}
                p_raw = {}
                for rn, ruv in rivals.items():
                    st = paired_stat_test(tale_uvs[mtag]["NDCG@10"], ruv["NDCG@10"])
                    stats[mtag][f"vs_{rn}"] = st
                    p_raw[f"vs_{rn}"] = st["p_wilcoxon"]
                st_b = paired_stat_test(tale_uvs[mtag]["NDCG@10"], tale_uvs[base_tag]["NDCG@10"])
                stats[mtag][f"vs_{base_tag}"] = st_b
                p_raw[f"vs_{base_tag}"] = st_b["p_wilcoxon"]
                ph = holm_correction(p_raw)
                for k in stats[mtag]:
                    stats[mtag][k]["p_holm"] = ph[k]

            d_evals[d_tag] = {"d": d_use, "hybrids": hybrids, "stats": stats}

        res_2a[ds_name] = {
            "d_grid": d_grid,
            "val_d_curve": val_d_curve,
            "test_d_curve": test_d_curve,
            "best_d": best_d,
            "Personal-Freq": pf_res,
            "Personal-Recent": pr_res,
            "ACT-R_BLA_star": ac_star_res,
            "ACT-R_BLA_0.1": ac_01_res,
            "hybrid_results": d_evals,
        }
        print(f"  [{ds_name}] Val d-curve: {val_d_curve}", flush=True)
        print(f"  [{ds_name}] best_d={best_d} -> ACT-R N@10={ac_star_res['NDCG@10']:.3f} (Freq={pf_res['NDCG@10']:.3f})", flush=True)
        hb = d_evals["d_star"]["hybrids"]["TALE_ML_Both+ACTR"]
        sb = d_evals["d_star"]["stats"]["TALE_ML_Both+ACTR"]
        print(
            f"  [{ds_name}] TALE_Both+ACT-R (d={best_d}, w={hb['best_w_actr']}): N@10={hb['NDCG@10']:.3f} R@10={hb['Recall@10']:.3f} | "
            f"vs ACT-R: {sb['vs_ACT-R_BLA']['abs_diff']:+.3f} (pH={sb['vs_ACT-R_BLA']['p_holm']:.2e}) | "
            f"vs Freq: {sb['vs_Personal-Freq']['abs_diff']:+.3f} (pH={sb['vs_Personal-Freq']['p_holm']:.2e}) | "
            f"vs TALE_Both: {sb['vs_TALE_ML_Both']['abs_diff']:+.3f} (pH={sb['vs_TALE_ML_Both']['p_holm']:.2e})",
            flush=True,
        )

    out["stage2a_actr_d_and_hybrids"] = res_2a
    save_fn()


def run_2b_lmax_sensitivity(ra_8k, v4_p1, out, save_fn):
    print("\n" + "=" * 78)
    print("STAGE 2B: History-Length L_max in {50, 100, 200} Sensitivity on FSQ-TKY & Gowalla")
    print("=" * 78, flush=True)
    res_2b = {}

    for ds_name in ("Foursquare-TKY", "Gowalla"):
        seqs, n_u, n_i = load_dataset(ds_name)
        val_seqs = build_val_sequences(seqs)
        base_cfg = ra_8k[ds_name]["base_tale_cfg"]
        reg, beta, tau_inf, win_days, tau0 = (
            base_cfg["reg_weight"], base_cfg["beta"], base_cfg["tau_inf"], base_cfg["window_days"], base_cfg["tau0"]
        )
        tc_val = compute_causal_trend_counts(val_seqs, window_days=win_days)
        tc_te = compute_causal_trend_counts(seqs, window_days=win_days)
        _, exp_9 = get_tau_grids(ds_name, tau0, True)
        exp_9 = [float(x) for x in exp_9]

        exp9_cfg = v4_p1["exp9_curves_and_constant"][ds_name]["pure_exp_9_summary"]["unmasked"]["best_cfg"]
        ml_cfg = ra_8k[ds_name]["unmasked_results"]["ML_Exact"]["best_cfg"]
        d_star = out["stage2a_actr_d_and_hybrids"][ds_name]["best_d"]

        ds_lmax = {"tale": {}, "baselines_truncated": {}}
        for L in (50, 100, 200):
            # Truncated Personal-Freq & ACT-R BLA(d*)
            (pf_l, _), (_, _), (ac_l, _) = eval_personal_and_actr_trunc(seqs, n_i, d_actr=d_star, max_history=L)
            ds_lmax["baselines_truncated"][str(L)] = {"Personal-Freq": pf_l, "ACT-R_BLA": ac_l}

            pre_val_L = preextract_tale_pairs_with_pos(val_seqs, L, tc_val)
            pre_te_L = preextract_tale_pairs_with_pos(seqs, L, tc_te)
            inf_val_L = preextract_inf_data(val_seqs, L)
            inf_te_L = preextract_inf_data(seqs, L)
            Xp_te, tgt_te, seen_te = build_X_inf_fast(inf_te_L, n_i, "positional", tau_inf)
            _, tgt_v_ref, seen_v_ref = build_X_inf_fast(inf_val_L, n_i, "positional", tau_inf)
            bu_L = 1500 if n_i > 10000 else 3000
            seen_b_te_L = prebuild_seen_batches(seen_te, bu_L)
            seen_b_val_L = prebuild_seen_batches(seen_v_ref, bu_L)

            l_entry = {}
            for kname, cfg in [("Pure_Exp_9tau", exp9_cfg), ("ML_Exact", ml_cfg)]:
                kn_eval = "Pure_Exp" if kname == "Pure_Exp_9tau" else kname
                # Fit test Gram at L
                w_te = eval_temporal_kernel(pre_te_L["src_dt"], cfg["tau_train"], kn_eval, cfg["param"])
                Pt_np, Pt_g, Kt, Kdt = fit_tale_gram_safe(pre_te_L, n_i, reg, beta, w_te)
                Wt_np, Wt_g = build_W_dense_fast(Pt_np, Pt_g, Kdt)
                free_gram(Pt_np, Pt_g, Kt, Kdt)
                (mn_tr, mr_tr), (un_tr, ur_tr) = eval_with_W_fast(
                    Wt_np, Wt_g, Xp_te, tgt_te, seen_te, n_i, True, seen_batches=seen_b_te_L
                )

                # Tune tau_q on val at L for Both
                w_val = eval_temporal_kernel(pre_val_L["src_dt"], cfg["tau_train"], kn_eval, cfg["param"])
                Pv_np, Pv_g, Kv, Kdv = fit_tale_gram_safe(pre_val_L, n_i, reg, beta, w_val)
                Wv_np, Wv_g = build_W_dense_fast(Pv_np, Pv_g, Kdv)
                free_gram(Pv_np, Pv_g, Kv, Kdv)
                best_tq_u, best_vu = None, -1.0
                for tq in exp_9:
                    Xv, tgtv, seenv = build_X_inf_fast(inf_val_L, n_i, "realtime", tq, kn_eval, cfg["param"])
                    _, (un10_v, _) = eval_with_W_fast(
                        Wv_np, Wv_g, Xv, tgtv, seenv, n_i, True, seen_batches=seen_b_val_L
                    )
                    sc = float(np.mean(un10_v))
                    if sc > best_vu:
                        best_vu, best_tq_u = sc, tq
                del Wv_np, Wv_g

                Xt_b, _, _ = build_X_inf_fast(inf_te_L, n_i, "realtime", best_tq_u, kn_eval, cfg["param"])
                (mn_b, mr_b), (un_b, ur_b) = eval_with_W_fast(
                    Wt_np, Wt_g, Xt_b, tgt_te, seen_te, n_i, True, seen_batches=seen_b_te_L
                )
                del Wt_np, Wt_g
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                l_entry[kname] = {
                    "Train-Only": {
                        "Unmasked_NDCG10": round(float(np.mean(un_tr)), 4),
                        "Unmasked_Recall10": round(float(np.mean(ur_tr)), 4),
                        "Masked_NDCG10": round(float(np.mean(mn_tr)), 4),
                    },
                    "Both": {
                        "tau_q": best_tq_u,
                        "Unmasked_NDCG10": round(float(np.mean(un_b)), 4),
                        "Unmasked_Recall10": round(float(np.mean(ur_b)), 4),
                        "Masked_NDCG10": round(float(np.mean(mn_b)), 4),
                    },
                }

            ds_lmax["tale"][str(L)] = l_entry
            print(
                f"  [{ds_name} L={L:3d}] Pure_Exp Tr={l_entry['Pure_Exp_9tau']['Train-Only']['Unmasked_NDCG10']:.2f} Both={l_entry['Pure_Exp_9tau']['Both']['Unmasked_NDCG10']:.2f} | "
                f"ML Tr={l_entry['ML_Exact']['Train-Only']['Unmasked_NDCG10']:.2f} Both={l_entry['ML_Exact']['Both']['Unmasked_NDCG10']:.2f} | "
                f"Freq={pf_l['NDCG@10']:.2f} ACT-R={ac_l['NDCG@10']:.2f}",
                flush=True,
            )

        # Full baseline reference
        (pf_f, _), (_, _), (ac_f, _) = eval_personal_and_actr_trunc(seqs, n_i, d_actr=d_star, max_history=None)
        ds_lmax["baselines_truncated"]["Full"] = {"Personal-Freq": pf_f, "ACT-R_BLA": ac_f}
        res_2b[ds_name] = ds_lmax

    out["stage2b_lmax_sensitivity"] = res_2b
    save_fn()


def run_2c_periodic_beta_grid(ra_8k, out, save_fn):
    print("\n" + "=" * 78)
    print("STAGE 2C: Periodic Modulation beta Grid [0.0, 0.05, 0.15, 0.25, 0.50] on Mobility")
    print("=" * 78, flush=True)
    beta_grid = [0.0, 0.05, 0.15, 0.25, 0.50]
    res_2c = {}

    for ds_name in ("Foursquare-TKY", "Gowalla"):
        seqs, n_u, n_i = load_dataset(ds_name)
        val_seqs = build_val_sequences(seqs)
        base_cfg = ra_8k[ds_name]["base_tale_cfg"]
        reg, beta, tau_inf, win_days = base_cfg["reg_weight"], base_cfg["beta"], base_cfg["tau_inf"], base_cfg["window_days"]
        ml_cfg = ra_8k[ds_name]["unmasked_results"]["ML_Exact"]["best_cfg"]
        tc_val = compute_causal_trend_counts(val_seqs, window_days=win_days)
        tc_te = compute_causal_trend_counts(seqs, window_days=win_days)
        pre_val = preextract_tale_pairs(val_seqs, 50, tc_val)
        pre_te = preextract_tale_pairs(seqs, 50, tc_te)

        ds_beta = {"beta_grid": beta_grid, "kappa": 2.5, "Full_Osc_1d_7d": {}, "Envelope_Only_1d_7d": {}}
        for b_osc in beta_grid:
            for env_only, vkey in [(False, "Full_Osc_1d_7d"), (True, "Envelope_Only_1d_7d")]:
                ocfg = None if b_osc == 0.0 else {"periods": [1.0, 7.0], "betas": [b_osc, b_osc], "kappa": 2.5, "envelope_only": env_only}
                _, _, mvu, _ = run_tale_kernel_safe(
                    val_seqs, n_i, 50, reg, ml_cfg["tau_train"], "ML_Exact", ml_cfg["param"], beta, tau_inf, tc_val,
                    eval_unmasked=True, osc_cfg=ocfg, pre=pre_val,
                )
                _, _, mtu, _ = run_tale_kernel_safe(
                    seqs, n_i, 50, reg, ml_cfg["tau_train"], "ML_Exact", ml_cfg["param"], beta, tau_inf, tc_te,
                    eval_unmasked=True, osc_cfg=ocfg, pre=pre_te,
                )
                ds_beta[vkey][str(b_osc)] = {"val_NDCG10": mvu["NDCG@10"], "test_NDCG10": mtu["NDCG@10"]}
        for vkey in ("Full_Osc_1d_7d", "Envelope_Only_1d_7d"):
            best_b = max(beta_grid, key=lambda b: ds_beta[vkey][str(b)]["val_NDCG10"])
            ds_beta[f"best_beta_{vkey}"] = best_b
        res_2c[ds_name] = ds_beta
        print(
            f"  [{ds_name}] Full_Osc val by beta: { {str(b): ds_beta['Full_Osc_1d_7d'][str(b)]['val_NDCG10'] for b in beta_grid} } -> best_beta={ds_beta['best_beta_Full_Osc_1d_7d']}",
            flush=True,
        )
        print(
            f"  [{ds_name}] Env_Only val by beta: { {str(b): ds_beta['Envelope_Only_1d_7d'][str(b)]['val_NDCG10'] for b in beta_grid} } -> best_beta={ds_beta['best_beta_Envelope_Only_1d_7d']}",
            flush=True,
        )

    out["stage2c_periodic_beta_grid"] = res_2c
    save_fn()


def run_2d_2e_shuffle_and_leakage(ra_8k, v4_p1, out, save_fn):
    print("\n" + "=" * 78)
    print("STAGE 2D & 2E: Shuffled_TS (3 Regimes) + Direct TALE(Both) t_now Leakage & Quad Audit")
    print("=" * 78, flush=True)
    res_2d = {}
    res_2e = {}

    for ds_name in DATASETS:
        seqs, n_u, n_i = load_dataset(ds_name)
        prim_mode = "unmasked" if ds_name in ("Foursquare-TKY", "Gowalla") else "masked"
        prim_unm = prim_mode == "unmasked"
        base_cfg = ra_8k[ds_name]["base_tale_cfg"]
        reg, beta, tau_inf, win_days = base_cfg["reg_weight"], base_cfg["beta"], base_cfg["tau_inf"], base_cfg["window_days"]

        p01_s = v4_p1["table9_p01_9tau"][ds_name][prim_mode]["summary"]
        ml_tr_cfg = p01_s["Train-Only"]["ML_Exact"]["cfg"]
        ml_inf_cfg = p01_s["Inference-Only"]["ML_Exact"]["cfg"]
        ml_both_cfg = p01_s["Both"]["ML_Exact"]["cfg"]

        # Unshuffled reference vectors on primary mode
        tc_te = compute_causal_trend_counts(seqs, window_days=win_days)
        pre_te = preextract_tale_pairs_with_pos(seqs, 50, tc_te)
        inf_pre_te = preextract_inf_data(seqs, 50)

        def eval_regime_vec(sequences_use, pre_use, inf_pre_use, tc_use, kn, tr_cfg, inf_cfg, regime):
            if regime == "Inference-Only":
                w_s = np.exp(-(pre_use["src_pos"] - 1.0) / max(tau_inf, 1e-9))
                Xt, tgtt, seent = build_X_inf_fast(inf_pre_use, n_i, "realtime", inf_cfg["tau_q"], kn, inf_cfg["param"])
            elif regime == "Train-Only":
                w_s = eval_temporal_kernel(pre_use["src_dt"], tr_cfg["tau_train"], kn, tr_cfg["param"])
                Xt, tgtt, seent = build_X_inf_fast(inf_pre_use, n_i, "positional", tau_inf)
            elif regime == "Both":
                w_s = eval_temporal_kernel(pre_use["src_dt"], tr_cfg["tau_train"], kn, tr_cfg["param"])
                Xt, tgtt, seent = build_X_inf_fast(inf_pre_use, n_i, "realtime", inf_cfg["tau_q"], kn, inf_cfg["param"])
            P_np, P_g, K_sp, Kd_g = fit_tale_gram_safe(pre_use, n_i, reg, beta, w_s)
            (mn10, mr10), (un10, ur10) = eval_with_gram_fast(P_np, P_g, K_sp, Kd_g, Xt, tgtt, seent, n_i, prim_unm)
            free_gram(P_np, P_g, K_sp, Kd_g)
            return (un10 if prim_unm else mn10), (ur10 if prim_unm else mr10)

        # Unshuffled reference
        orig_vecs = {}
        orig_vecs["Train-Only"], _ = eval_regime_vec(seqs, pre_te, inf_pre_te, tc_te, "ML_Exact", ml_tr_cfg, ml_tr_cfg, "Train-Only")
        orig_vecs["Inference-Only"], _ = eval_regime_vec(seqs, pre_te, inf_pre_te, tc_te, "ML_Exact", ml_inf_cfg, ml_inf_cfg, "Inference-Only")
        orig_vecs["Both"], _ = eval_regime_vec(seqs, pre_te, inf_pre_te, tc_te, "ML_Exact", ml_both_cfg, ml_both_cfg, "Both")

        # 2D: Gap-shuffled timestamps across ALL THREE regimes!
        shuf_seqs = shuffle_user_gaps(seqs, seed=42)
        tc_sh = compute_causal_trend_counts(shuf_seqs, window_days=win_days)
        pre_sh = preextract_tale_pairs_with_pos(shuf_seqs, 50, tc_sh)
        inf_pre_sh = preextract_inf_data(shuf_seqs, 50)

        shuf_vecs = {}
        shuf_vecs["Train-Only"], _ = eval_regime_vec(shuf_seqs, pre_sh, inf_pre_sh, tc_sh, "ML_Exact", ml_tr_cfg, ml_tr_cfg, "Train-Only")
        shuf_vecs["Inference-Only"], _ = eval_regime_vec(shuf_seqs, pre_sh, inf_pre_sh, tc_sh, "ML_Exact", ml_inf_cfg, ml_inf_cfg, "Inference-Only")
        shuf_vecs["Both"], _ = eval_regime_vec(shuf_seqs, pre_sh, inf_pre_sh, tc_sh, "ML_Exact", ml_both_cfg, ml_both_cfg, "Both")

        ds_2d = {"mode": prim_mode, "regimes": {}}
        p_sh = {}
        for rname in ("Train-Only", "Inference-Only", "Both"):
            st = paired_stat_test(shuf_vecs[rname], orig_vecs[rname])
            ds_2d["regimes"][rname] = {
                "Orig_NDCG10": round(float(np.mean(orig_vecs[rname])), 4),
                "Shuf_NDCG10": round(float(np.mean(shuf_vecs[rname])), 4),
                "Shuf_minus_Orig": st["abs_diff"],
                "ci95": st["ci95_abs"],
                "p_wilcoxon": st["p_wilcoxon"],
            }
            p_sh[rname] = st["p_wilcoxon"]
        ph_sh = holm_correction(p_sh)
        for rname in ("Train-Only", "Inference-Only", "Both"):
            ds_2d["regimes"][rname]["p_holm"] = ph_sh[rname]
        res_2d[ds_name] = ds_2d
        print(
            f"  [2D {ds_name:14s}] Tr: {ds_2d['regimes']['Train-Only']['Shuf_minus_Orig']:+.3f} (pH={ph_sh['Train-Only']:.2e}) | "
            f"Inf: {ds_2d['regimes']['Inference-Only']['Shuf_minus_Orig']:+.3f} (pH={ph_sh['Inference-Only']:.2e}) | "
            f"Both: {ds_2d['regimes']['Both']['Shuf_minus_Orig']:+.3f} (pH={ph_sh['Both']:.2e})",
            flush=True,
        )

        # 2E: Direct 2x2 Leakage (t_last vs t_target) x Quadrature (ML_Exact vs ML_Quad24_Old) on TALE+ML (Both)!
        # Fit Exact Gram once, Q24 Gram once on primary Both config
        w_ex = eval_temporal_kernel(pre_te["src_dt"], ml_both_cfg["tau_train"], "ML_Exact", ml_both_cfg["param"])
        Pe_np, Pe_g, Ke, Kde = fit_tale_gram_safe(pre_te, n_i, reg, beta, w_ex)

        Xe_noleak, tgtt, seent = build_X_inf_custom(seqs, n_i, 50, "ML_Exact", ml_both_cfg["tau_q"], ml_both_cfg["param"], use_target_tnow=False)
        Xe_leak, _, _ = build_X_inf_custom(seqs, n_i, 50, "ML_Exact", ml_both_cfg["tau_q"], ml_both_cfg["param"], use_target_tnow=True)
        (mn_nl_e, _), (un_nl_e, _) = eval_with_gram_fast(Pe_np, Pe_g, Ke, Kde, Xe_noleak, tgtt, seent, n_i, prim_unm)
        (mn_lk_e, _), (un_lk_e, _) = eval_with_gram_fast(Pe_np, Pe_g, Ke, Kde, Xe_leak, tgtt, seent, n_i, prim_unm)
        free_gram(Pe_np, Pe_g, Ke, Kde)

        w_q24 = eval_temporal_kernel(pre_te["src_dt"], ml_both_cfg["tau_train"], "ML_Quad24_Old", ml_both_cfg["param"])
        Pq_np, Pq_g, Kq, Kdq = fit_tale_gram_safe(pre_te, n_i, reg, beta, w_q24)
        Xq_noleak, _, _ = build_X_inf_custom(seqs, n_i, 50, "ML_Quad24_Old", ml_both_cfg["tau_q"], ml_both_cfg["param"], use_target_tnow=False)
        Xq_leak, _, _ = build_X_inf_custom(seqs, n_i, 50, "ML_Quad24_Old", ml_both_cfg["tau_q"], ml_both_cfg["param"], use_target_tnow=True)
        (mn_nl_q, _), (un_nl_q, _) = eval_with_gram_fast(Pq_np, Pq_g, Kq, Kdq, Xq_noleak, tgtt, seent, n_i, prim_unm)
        (mn_lk_q, _), (un_lk_q, _) = eval_with_gram_fast(Pq_np, Pq_g, Kq, Kdq, Xq_leak, tgtt, seent, n_i, prim_unm)
        free_gram(Pq_np, Pq_g, Kq, Kdq)

        v_nle = un_nl_e if prim_unm else mn_nl_e
        v_lke = un_lk_e if prim_unm else mn_lk_e
        v_nlq = un_nl_q if prim_unm else mn_nl_q
        v_lkq = un_lk_q if prim_unm else mn_lk_q

        # Also check empirical quantiles p50/p90/p99 of x = dt / tau_train in TALE
        x_tr = pre_te["src_dt"] / ml_both_cfg["tau_train"]
        st_leak = paired_stat_test(v_lke, v_nle)
        st_q24 = paired_stat_test(v_nle, v_nlq)

        res_2e[ds_name] = {
            "mode": prim_mode,
            "cfg": ml_both_cfg,
            "x_p50": round(float(np.percentile(x_tr, 50)), 2),
            "x_p90": round(float(np.percentile(x_tr, 90)), 1),
            "x_p99": round(float(np.percentile(x_tr, 99)), 1),
            "pct_x_gt_1e3": round(float(np.mean(x_tr > 1000.0) * 100.0), 2),
            "NoLeak+Exact": round(float(np.mean(v_nle)), 4),
            "NoLeak+Q24": round(float(np.mean(v_nlq)), 4),
            "Leak+Exact": round(float(np.mean(v_lke)), 4),
            "Leak+Q24": round(float(np.mean(v_lkq)), 4),
            "Leak_minus_NoLeak_Exact": st_leak,
            "Exact_minus_Q24_NoLeak": st_q24,
        }
        print(
            f"  [2E {ds_name:14s}] NoLeak+Ex={res_2e[ds_name]['NoLeak+Exact']:.3f} NoLeak+Q24={res_2e[ds_name]['NoLeak+Q24']:.3f} | "
            f"Leak+Ex={res_2e[ds_name]['Leak+Exact']:.3f} (diff={st_leak['abs_diff']:+.3f}, p={st_leak['p_wilcoxon']:.2e}) | %(x>1e3)={res_2e[ds_name]['pct_x_gt_1e3']:.1f}%",
            flush=True,
        )

    out["stage2d_shuffled_ts_3regimes"] = res_2d
    out["stage2e_tale_both_leakage_quad"] = res_2e
    save_fn()


def run_2f_complete_global_split(ra_8k, v4_p1, out, save_fn):
    print("\n" + "=" * 78)
    print("STAGE 2F: Complete 90% Global Temporal Split (9-tau Pure_Exp, Unm SLIST, Both, ACT-R, Freq)")
    print("=" * 78, flush=True)
    res_2f = {}

    for ds_name in DATASETS:
        seqs, n_u, n_i = load_dataset(ds_name)
        gt_seqs, t_cut = build_global_temporal_split(seqs, train_frac=0.90)
        base_cfg = ra_8k[ds_name]["base_tale_cfg"]
        reg, beta, tau_inf, win_days = base_cfg["reg_weight"], base_cfg["beta"], base_cfg["tau_inf"], base_cfg["window_days"]
        tc_gt = compute_causal_trend_counts(gt_seqs, window_days=win_days)
        pre_gt = preextract_tale_pairs_with_pos(gt_seqs, 50, tc_gt)
        inf_gt = preextract_inf_data(gt_seqs, 50)
        prim_unm = ds_name in ("Foursquare-TKY", "Gowalla")
        prim_mode = "unmasked" if prim_unm else "masked"
        mode_k = "unmasked_results" if prim_unm else "masked_results"

        ds_gt = {"n_test_users": len(gt_seqs), "mode": prim_mode, "models": {}}

        # SLIST (Masked or Unmasked! For mobility Unmasked we compute SLIST Unmasked directly)
        if not prim_unm:
            s_sl, _ = run_slist_official(gt_seqs, n_i, reg_weight=reg, tau_pos=4.0, alpha_mix=0.7)
            ds_gt["models"]["SLIST"] = s_sl
        else:
            # Evaluate SLIST in Unmasked mode on gt_seqs (matching run_v3_part2_p03_repeat_baselines SLIST implementation)
            # Reconstruct SLIST sparse B and score unmasked
            src_r, src_c, src_w, tgt_r, tgt_c = [], [], [], [], []
            pair_n = 0
            for u, seq in enumerate(gt_seqs):
                tr = seq[:-1]
                if len(tr) > 50:
                    tr = tr[-50:]
                m = len(tr)
                its = [x[1] for x in tr]
                for j in range(1, m):
                    t_item = its[j]
                    for k in range(j):
                        w = math.exp(-(j - k) / 4.0)
                        src_r.append(pair_n)
                        src_c.append(its[k])
                        src_w.append(w)
                    tgt_r.append(pair_n)
                    tgt_c.append(t_item)
                    pair_n += 1
            if pair_n > 0:
                S_t = sp.csr_matrix((np.asarray(src_w, dtype=np.float32), (src_r, src_c)), shape=(pair_n, n_i), dtype=np.float32)
                T_t = sp.csr_matrix((np.ones(len(tgt_r), dtype=np.float32), (tgt_r, tgt_c)), shape=(pair_n, n_i), dtype=np.float32)
                G_t = (S_t.T @ S_t).toarray()
                C_t = (S_t.T @ T_t).toarray()
                del S_t, T_t
                # SLIS symmetric co-occurrence
                u_r, u_c, u_w = [], [], []
                for u, seq in enumerate(gt_seqs):
                    tr = seq[:-1][-50:]
                    m = len(tr)
                    for k, (_, it) in enumerate(tr):
                        u_r.append(u)
                        u_c.append(it)
                        u_w.append(math.exp(-(m - 1 - k) / 4.0))
                X_s = sp.csr_matrix((np.asarray(u_w, dtype=np.float32), (u_r, u_c)), shape=(len(gt_seqs), n_i), dtype=np.float32)
                G_s = (X_s.T @ X_s).toarray()
                G_sl = 0.7 * G_t + 0.3 * G_s
                G_sl[np.arange(n_i), np.arange(n_i)] += np.float32(reg)
                if n_i > 10000:
                    P_sl = cpu_sym_spd_inverse(G_sl)
                else:
                    Gt_s = torch.from_numpy(G_sl).cuda()
                    Lt_s = torch.linalg.cholesky(Gt_s)
                    P_sl = torch.cholesky_inverse(Lt_s).cpu().numpy()
                    del Gt_s, Lt_s
                    torch.cuda.empty_cache()
                del G_sl, G_t, G_s
                # Solve B2 = P @ C_t and B1 via diag/P
                diagP = np.maximum(np.diag(P_sl), 1e-8)
                B1 = -P_sl / diagP[None, :]
                np.fill_diagonal(B1, 0.0)
                B2 = P_sl @ C_t
                B_sl = (0.7 * B2 + 0.3 * B1).astype(np.float32)
                del P_sl, B1, B2, C_t
                tgts_gt = np.array([s[-1][1] for s in gt_seqs], dtype=np.int32)[:, None]
                seen_gt = [set(x[1] for x in s[:-1]) for s in gt_seqs]
                n_u_gt = len(gt_seqs)
                r10s, n10s, r20s, n20s = np.zeros(n_u_gt), np.zeros(n_u_gt), np.zeros(n_u_gt), np.zeros(n_u_gt)
                for u0 in range(0, n_u_gt, 1500):
                    u1 = min(n_u_gt, u0 + 1500)
                    sub = (X_s[u0:u1] @ B_sl).astype(np.float32)
                    r10s[u0:u1], n10s[u0:u1], r20s[u0:u1], n20s[u0:u1] = score_metrics_from_matrix(sub, tgts_gt[u0:u1], seen_gt[u0:u1], mask_seen=False)
                del B_sl
                gc.collect()
                ds_gt["models"]["SLIST"] = pack_summary(r10s, n10s, r20s, n20s, 0.0)[0]

        # Kernels: Pure_Exp (9-tau cfg!), TALE_Clipped, Simple_PowerLaw, Stretched_Exp, Log_Decay, ML_Exact (Train-Only), ML_Exact (Both)
        uv_gt = {}
        exp9_cfg = v4_p1["exp9_curves_and_constant"][ds_name]["pure_exp_9_summary"][prim_mode]["best_cfg"]
        both_ml_cfg = v4_p1["table9_p01_9tau"][ds_name][prim_mode]["summary"]["Both"]["ML_Exact"]["cfg"]

        jobs = [
            ("Pure_Exp_9tau", "Pure_Exp", exp9_cfg["tau_train"], exp9_cfg["param"], "Train-Only", None),
            ("TALE_Clipped", "TALE_Clipped", ra_8k[ds_name][mode_k]["TALE_Clipped"]["best_cfg"]["tau_train"], ra_8k[ds_name][mode_k]["TALE_Clipped"]["best_cfg"]["param"], "Train-Only", None),
            ("Simple_PowerLaw", "Simple_PowerLaw", ra_8k[ds_name][mode_k]["Simple_PowerLaw"]["best_cfg"]["tau_train"], ra_8k[ds_name][mode_k]["Simple_PowerLaw"]["best_cfg"]["param"], "Train-Only", None),
            ("Stretched_Exp", "Stretched_Exp", ra_8k[ds_name][mode_k]["Stretched_Exp"]["best_cfg"]["tau_train"], ra_8k[ds_name][mode_k]["Stretched_Exp"]["best_cfg"]["param"], "Train-Only", None),
            ("Log_Decay", "Log_Decay", ra_8k[ds_name][mode_k]["Log_Decay"]["best_cfg"]["tau_train"], ra_8k[ds_name][mode_k]["Log_Decay"]["best_cfg"]["param"], "Train-Only", None),
            ("ML_Exact", "ML_Exact", ra_8k[ds_name][mode_k]["ML_Exact"]["best_cfg"]["tau_train"], ra_8k[ds_name][mode_k]["ML_Exact"]["best_cfg"]["param"], "Train-Only", None),
            ("ML_Exact_Both", "ML_Exact", both_ml_cfg["tau_train"], both_ml_cfg["param"], "Both", both_ml_cfg["tau_q"]),
        ]
        fair_b_cfg = v4_p1.get("table9_mobility_both_fair_tautr", {}).get(ds_name, {}).get("ML_Exact", {}).get("cfg")
        if prim_unm and fair_b_cfg is not None:
            jobs.append(("ML_Exact_FairBoth", "ML_Exact", fair_b_cfg["tau_train"], fair_b_cfg["param"], "Both", fair_b_cfg["tau_q"]))
        for label, kn, tt, kp, regm, tq in jobs:
            w_tr = eval_temporal_kernel(pre_gt["src_dt"], tt, kn, kp)
            Pg_np, Pg_g, Kg, Kdg = fit_tale_gram_safe(pre_gt, n_i, reg, beta, w_tr)
            if regm == "Train-Only":
                Xg, tgtg, seeng = build_X_inf_fast(inf_gt, n_i, "positional", tau_inf)
            else:
                Xg, tgtg, seeng = build_X_inf_fast(inf_gt, n_i, "realtime", tq, kn, kp)
            (mn10, mr10), (un10, ur10) = eval_with_gram_fast(Pg_np, Pg_g, Kg, Kdg, Xg, tgtg, seeng, n_i, prim_unm)
            free_gram(Pg_np, Pg_g, Kg, Kdg)
            n10 = un10 if prim_unm else mn10
            r10 = ur10 if prim_unm else mr10
            ds_gt["models"][label] = {"NDCG@10": round(float(np.mean(n10)), 4), "Recall@10": round(float(np.mean(r10)), 4)}
            uv_gt[label] = n10

        # Mobility Unmasked repeat baselines & TALE_Both+ACT-R on Global Temporal Split
        if prim_unm:
            d_star = out["stage2a_actr_d_and_hybrids"][ds_name]["best_d"]
            w_hyb = out["stage2a_actr_d_and_hybrids"][ds_name]["hybrid_results"]["d_star"]["hybrids"]["TALE_ML_Both+ACTR"]["best_w_actr"]
            (pf_g, _), (_, _), (ac_g, _) = eval_personal_and_actr_trunc(gt_seqs, n_i, d_actr=d_star)
            ds_gt["models"]["Personal-Freq"] = pf_g
            ds_gt["models"]["ACT-R_BLA"] = ac_g

            A_gt = build_actr_log1p_sparse(gt_seqs, n_i, d_actr=d_star)
            Pt_np, Pt_g, Kt_gt, KTt_gt, Xt_gt, tgt_gt, seen_gt, _ = fit_tale_components_safe(
                gt_seqs, n_i, reg, both_ml_cfg["tau_train"], "ML_Exact", both_ml_cfg["param"], beta, tau_inf, tc_gt,
                inf_mode="Both", tau_inf_real=both_ml_cfg["tau_q"], alpha_inf_real=both_ml_cfg["param"],
            )
            th_gt = eval_tale_actr_hybrid_safe(Pt_np, Pt_g, Kt_gt, KTt_gt, Xt_gt, A_gt, tgt_gt, seen_gt, [w_hyb])
            free_gram(Pt_np, Pt_g, Kt_gt, KTt_gt)
            ds_gt["models"]["TALE_Both+ACTR"] = th_gt[w_hyb][0]
            ds_gt["models"]["TALE_Both+ACTR"]["d"] = d_star
            ds_gt["models"]["TALE_Both+ACTR"]["w"] = w_hyb

        st_ml_exp9 = paired_stat_test(uv_gt["ML_Exact"], uv_gt["Pure_Exp_9tau"])
        ds_gt["stats_ML_vs_Exp9"] = st_ml_exp9
        res_2f[ds_name] = ds_gt
        print(
            f"  [2F {ds_name:14s} n={len(gt_seqs):5d}] SLIST={ds_gt['models']['SLIST']['NDCG@10']:.3f} | "
            f"Exp9={ds_gt['models']['Pure_Exp_9tau']['NDCG@10']:.3f} | ML_Tr={ds_gt['models']['ML_Exact']['NDCG@10']:.3f} | "
            f"ML_Both={ds_gt['models']['ML_Exact_Both']['NDCG@10']:.3f}"
            + (f" | Freq={pf_g['NDCG@10']:.3f} | ACTR={ac_g['NDCG@10']:.3f} | Hyb={ds_gt['models']['TALE_Both+ACTR']['NDCG@10']:.3f}" if prim_unm else ""),
            flush=True,
        )

    out["stage2f_global_temporal_split"] = res_2f
    save_fn()


def run_2g_neural_lr_check(out, save_fn):
    print("\n" + "=" * 78)
    print("STAGE 2G: SASRec Learning-Rate Sensitivity [5e-4, 1e-3, 2e-3] on Amazon_Toys & Foursquare-TKY")
    print("=" * 78, flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    res_2g = {}

    specs = [
        ("Amazon_Toys", 50, 256, 128, 0.5, False),
        ("Foursquare-TKY", 100, 128, 128, 0.2, True),
    ]
    for ds_name, max_len, bs, d_model, drop, unm_eval in specs:
        seqs, n_u, n_i = load_dataset(ds_name)
        pack = SeqDatasetPack(seqs, n_i, max_len=max_len)
        lr_rows = {}
        best_lr, best_val = None, -1.0
        for lr_val in (5e-4, 1e-3, 2e-3):
            r42, _ = train_and_eval_one_seed(
                pack, "SASRec", d_model=d_model, dropout=drop, lr=lr_val, batch_size=bs,
                max_epochs=100, patience=10, seed=42, device=device, unmasked_eval=unm_eval,
            )
            lr_rows[str(lr_val)] = r42
            if r42["val_NDCG@10"] > best_val:
                best_val, best_lr = r42["val_NDCG@10"], lr_val
            print(
                f"  [2G {ds_name} SASRec lr={lr_val:.0e} s42] val={r42['val_NDCG@10']:.3f} | "
                f"test M-N@10={r42['NDCG@10']:.3f}" + (f" | U-N@10={r42.get('unmasked_NDCG@10',0):.3f}" if unm_eval else "") + f" ({r42['train_time_gpu_sec']:.1f}s)",
                flush=True,
            )

        extra_3seed = None
        if abs(best_lr - 1e-3) > 1e-9:
            per_sd = [lr_rows[str(best_lr)]]
            for sd in (102, 202):
                rs, _ = train_and_eval_one_seed(
                    pack, "SASRec", d_model=d_model, dropout=drop, lr=best_lr, batch_size=bs,
                    max_epochs=100, patience=10, seed=sd, device=device, unmasked_eval=unm_eval,
                )
                per_sd.append(rs)
            extra_3seed = {
                "best_lr": best_lr,
                "NDCG@10_mean": round(float(np.mean([r["NDCG@10"] for r in per_sd])), 4),
                "NDCG@10_std": round(float(np.std([r["NDCG@10"] for r in per_sd], ddof=1)), 4),
            }
            if unm_eval:
                extra_3seed["unmasked_NDCG@10_mean"] = round(float(np.mean([r["unmasked_NDCG@10"] for r in per_sd])), 4)
                extra_3seed["unmasked_NDCG@10_std"] = round(float(np.std([r["unmasked_NDCG@10"] for r in per_sd], ddof=1)), 4)
        res_2g[ds_name] = {"lr_sweep_seed42": lr_rows, "best_lr_val": best_lr, "best_lr_3seed": extra_3seed}
        del pack
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    out["stage2g_neural_lr_check"] = res_2g
    save_fn()


def main():
    t0 = time.time()
    ra_8k = json.load(open(os.path.join(P0_RES_DIR, "route_a_tale_8kernels_results.json"), encoding="utf-8"))
    v4_p1 = json.load(open(os.path.join(P0_RES_DIR, "v4_part1_fair_exp_results.json"), encoding="utf-8"))
    out_path = os.path.join(P0_RES_DIR, "v4_part2_controls_results.json")
    out = {}
    if os.path.exists(out_path):
        try:
            out = json.load(open(out_path, encoding="utf-8"))
        except Exception:
            out = {}

    def save_fn():
        with open(out_path, "w", encoding="utf-8") as fw:
            json.dump(out, fw, indent=2, ensure_ascii=False)
        print(f"  >>> Saved checkpoint -> {out_path} ({time.time()-t0:.1f}s)", flush=True)

    if "stage2a_actr_d_and_hybrids" not in out:
        run_2a_extended_actr_and_hybrids(ra_8k, v4_p1, out, save_fn)
    if "stage2b_lmax_sensitivity" not in out:
        run_2b_lmax_sensitivity(ra_8k, v4_p1, out, save_fn)
    if "stage2c_periodic_beta_grid" not in out:
        run_2c_periodic_beta_grid(ra_8k, out, save_fn)
    if "stage2d_shuffled_ts_3regimes" not in out or "stage2e_tale_both_leakage_quad" not in out:
        run_2d_2e_shuffle_and_leakage(ra_8k, v4_p1, out, save_fn)
    if "stage2f_global_temporal_split" not in out:
        run_2f_complete_global_split(ra_8k, v4_p1, out, save_fn)
    if "stage2g_neural_lr_check" not in out:
        run_2g_neural_lr_check(out, save_fn)

    print(f"\nALL V4 STAGE 2 COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
