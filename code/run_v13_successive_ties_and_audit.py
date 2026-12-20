"""
V13 Targeted Supplementary Audit & Sensitivity Suite (DMKD Reproducibility Suite):
  - Module A3(b): Successive-target same-timestamp tie-breaking sensitivity
                  (orig, item_id_asc, rand_101, rand_202, rand_303) across all
                  4 high-tie benchmarks (MovieLens-1M, Amazon_Toys, Amazon_Beauty, Amazon_Sports),
                  re-tuning hyperparameters strictly on (T80, T90] Successive validation targets.
                  Reports macro/micro NDCG@10, ML - Exp (Tr & Bo), Pos-Only - Both ML,
                  paired t-test p-values, selected scales, and <1d vs >=1d gap buckets.
  - Module B3:    Empirical inter-event training-lag quantiles (P10..P99) across all 7 datasets
                  to document our domain-chosen 5-scale + inf grids.
  - Module B4:    KuaiRec timestamp distribution across the 63-day span (quantifying the
                  40-item recency cap's temporal concentration before T80 vs after T90).

Saves incrementally to: p0_experiments/results/v13_audit_results.json
"""

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from core import load_dataset
from run_v11_closed_form_main import (
    DATASETS as ALL_7_DATASETS,
    POS_INF_CURVE_HORIZONS,
    POS_INF_CURVE_LABELS,
    POS_INF_TUNE_LABELS,
    POS_TR_HORIZONS,
    POS_TR_LABELS,
    TAU_GRID_6,
    build_X_pos,
    build_X_rt,
    eval_kernel_v11,
    paired_stats_v11,
    prepare_bundle_arrays,
    tau_lbl,
)
from run_v12_audit_and_sensitivity import (
    _gap_bucket_stats,
    aggregate_macro_by_user,
    build_gts90_multi_target_bundles,
    eval_queries_fast,
    permute_same_ts,
    prebuild_csr_chunks,
    prebuild_seen_blocks,
    solve_W_fast,
)

RES_DIR = HERE / "results"
OUT_PATH = RES_DIR / "v13_audit_results.json"
HIGH_TIE_DATASETS = ["MovieLens-1M", "Amazon_Toys", "Amazon_Beauty", "Amazon_Sports"]


def _upload_W_once(W_h, n_i):
    if not torch.cuda.is_available():
        return None
    if "W_g" in W_h:
        return W_h["W_g"].to("cuda")
    if "W_np" in W_h and n_i <= 13000 and W_h["W_np"].flags["C_CONTIGUOUS"]:
        try:
            return torch.from_numpy(W_h["W_np"]).to("cuda")
        except RuntimeError:
            torch.cuda.empty_cache()
            return None
    return None


def compute_b3_lag_quantiles_and_b4_kuairec():
    lag_quantiles = {}
    kuairec_ts_dist = {}
    for ds_name in ALL_7_DATASETS:
        seqs, n_u, n_i = load_dataset(ds_name)
        all_ts = np.array([ev[0] for s in seqs for ev in s], dtype=np.float64) / 86400.0
        t_min, t_max = float(all_ts.min()), float(all_ts.max())
        t80, t90 = float(np.quantile(all_ts, 0.80)), float(np.quantile(all_ts, 0.90))
        # Adjacent inter-event lags within training prefixes (<= T90) in days
        adj_lags = []
        prefix_to_target_lags = []
        t90_sec = t90 * 86400.0
        for s in seqs:
            tr = [ev for ev in s if ev[0] <= t90_sec]
            if len(tr) >= 2:
                ts_tr = [ev[0] / 86400.0 for ev in tr[-50:]]
                for k in range(1, len(ts_tr)):
                    adj_lags.append(max(0.0, ts_tr[k] - ts_tr[k - 1]))
                t_last = ts_tr[-1]
                for k in range(len(ts_tr) - 1):
                    prefix_to_target_lags.append(max(0.0, t_last - ts_tr[k]))
        adj_arr = np.asarray(adj_lags, dtype=np.float64)
        pos_adj = adj_arr[adj_arr > 0]
        p2t_arr = np.asarray(prefix_to_target_lags, dtype=np.float64)
        pos_p2t = p2t_arr[p2t_arr > 0]
        lag_quantiles[ds_name] = {
            "tau_grid_6_days": [float(x) if x is not None else None for x in TAU_GRID_6[ds_name]],
            "adj_lag_all_q": {
                q_lbl: round(float(np.quantile(adj_arr, q)), 5)
                for q_lbl, q in [("P10", 0.10), ("P25", 0.25), ("P50", 0.50), ("P75", 0.75), ("P90", 0.90), ("P99", 0.99)]
            },
            "adj_lag_nonzero_q": {
                q_lbl: round(float(np.quantile(pos_adj, q)), 5)
                for q_lbl, q in [("P10", 0.10), ("P25", 0.25), ("P50", 0.50), ("P75", 0.75), ("P90", 0.90), ("P99", 0.99)]
            } if len(pos_adj) > 0 else {},
            "prefix_to_last_all_q": {
                q_lbl: round(float(np.quantile(p2t_arr, q)), 5)
                for q_lbl, q in [("P10", 0.10), ("P25", 0.25), ("P50", 0.50), ("P75", 0.75), ("P90", 0.90), ("P99", 0.99)]
            },
            "prefix_to_last_nonzero_q": {
                q_lbl: round(float(np.quantile(pos_p2t, q)), 5)
                for q_lbl, q in [("P10", 0.10), ("P25", 0.25), ("P50", 0.50), ("P75", 0.75), ("P90", 0.90), ("P99", 0.99)]
            } if len(pos_p2t) > 0 else {},
        }
        if ds_name == "KuaiRec":
            rel_d = all_ts - t_min
            span = t_max - t_min
            q1 = float(np.mean(rel_d <= 0.25 * span) * 100.0)
            q2 = float(np.mean((rel_d > 0.25 * span) & (rel_d <= 0.50 * span)) * 100.0)
            q3 = float(np.mean((rel_d > 0.50 * span) & (rel_d <= 0.75 * span)) * 100.0)
            q4 = float(np.mean(rel_d > 0.75 * span) * 100.0)
            kuairec_ts_dist = {
                "span_days": round(span, 2),
                "T80_day_offset": round(t80 - t_min, 2),
                "T90_day_offset": round(t90 - t_min, 2),
                "T80_span_frac_pct": round((t80 - t_min) / span * 100.0, 2),
                "T90_span_frac_pct": round((t90 - t_min) / span * 100.0, 2),
                "pct_interactions_by_calendar_quarter": {
                    "Q1_0_25pct": round(q1, 2),
                    "Q2_25_50pct": round(q2, 2),
                    "Q3_50_75pct": round(q3, 2),
                    "Q4_75_100pct": round(q4, 2),
                },
                "pct_interactions_first_half_span": round(q1 + q2, 2),
                "pct_interactions_second_half_span": round(q3 + q4, 2),
                "pct_users_at_40_cap": round(float(np.mean([len(s) >= 40 for s in seqs]) * 100.0), 2),
            }
    return lag_quantiles, kuairec_ts_dist


def run_successive_ties_dataset(ds_name, base_cfg, v12_ds_succ):
    t0 = time.time()
    seqs, n_u, n_i = load_dataset(ds_name)
    reg = float(base_cfg["reg_weight"])
    beta = float(base_cfg["beta"])
    win_days = float(base_cfg["window_days"])
    tau_grid = TAU_GRID_6[ds_name]
    b_q = 8192 if n_i <= 5000 else (2048 if n_i <= 14000 else 1500)

    # Seed orig directly from V12 verified Successive record
    res_ord = {
        "orig": {
            "tr_Exp": v12_ds_succ["train_only"]["Pure_Exp"]["NDCG@10"],
            "tr_ML": v12_ds_succ["train_only"]["ML_Exact"]["NDCG@10"],
            "tr_diff": round(v12_ds_succ["stats"]["train_only_ML_vs_Exp"]["abs_diff"], 4),
            "tr_p": float(v12_ds_succ["stats"]["train_only_ML_vs_Exp"]["p_ttest"]),
            "tr_Exp_micro": v12_ds_succ["train_only"]["Pure_Exp"]["micro_NDCG@10"],
            "tr_ML_micro": v12_ds_succ["train_only"]["ML_Exact"]["micro_NDCG@10"],
            "bo_Exp": v12_ds_succ["both"]["Pure_Exp"]["NDCG@10"],
            "bo_ML": v12_ds_succ["both"]["ML_Exact"]["NDCG@10"],
            "bo_diff": round(v12_ds_succ["stats"]["both_ML_vs_Exp"]["abs_diff"], 4),
            "bo_p": float(v12_ds_succ["stats"]["both_ML_vs_Exp"]["p_ttest"]),
            "bo_Exp_micro": v12_ds_succ["both"]["Pure_Exp"]["micro_NDCG@10"],
            "bo_ML_micro": v12_ds_succ["both"]["ML_Exact"]["micro_NDCG@10"],
            "Pos_Only": v12_ds_succ["positional_only"]["NDCG@10"],
            "Pos_minus_BothML": round(v12_ds_succ["stats"]["pos_only_vs_Both_ML"]["abs_diff"], 4),
            "lt1d_bo_diff": v12_ds_succ["gap_buckets_both"]["<1d"].get("diff_pp"),
            "lt1d_n": v12_ds_succ["gap_buckets_both"]["<1d"].get("n"),
            "tr_Exp_cfg": [v12_ds_succ["train_only"]["Pure_Exp"]["tau_train"], v12_ds_succ["train_only"]["Pure_Exp"]["tau_inf"]],
            "tr_ML_cfg": [v12_ds_succ["train_only"]["ML_Exact"]["tau_train"], v12_ds_succ["train_only"]["ML_Exact"]["shape"], v12_ds_succ["train_only"]["ML_Exact"]["tau_inf"]],
            "bo_Exp_cfg": [v12_ds_succ["both"]["Pure_Exp"]["tau_train"], v12_ds_succ["both"]["Pure_Exp"]["tau_q"]],
            "bo_ML_cfg": [v12_ds_succ["both"]["ML_Exact"]["tau_train"], v12_ds_succ["both"]["ML_Exact"]["shape"], v12_ds_succ["both"]["ML_Exact"]["tau_q"]],
        }
    }

    orders = [
        ("item_id_asc", "item_id_asc", 0),
        ("rand_101", "random", 101),
        ("rand_202", "random", 202),
        ("rand_303", "random", 303),
    ]

    for oname, omode, oseed in orders:
        to0 = time.time()
        s_use = permute_same_ts(seqs, mode=omode, seed=oseed)
        mb = build_gts90_multi_target_bundles(s_use, n_i, max_seq_len=50)
        pre_val, _ = prepare_bundle_arrays({"train_seqs": mb["val_train_seqs"], "eval_seqs": mb["val_train_seqs"][:1]}, win_days, max_seq_len=50)
        pre_te, _ = prepare_bundle_arrays({"train_seqs": mb["te_train_seqs"], "eval_seqs": mb["te_train_seqs"][:1]}, win_days, max_seq_len=50)
        scb_v = np.power(pre_val["src_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None
        wt_v = np.power(pre_val["tgt_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None
        scb_t = np.power(pre_te["src_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None
        wt_t = np.power(pre_te["tgt_cnt"], beta).astype(np.float32) if abs(beta) > 1e-12 else None

        inf_v, seen_v, n_uv = mb["val_targets"]["Successive"]
        inf_t, seen_t, n_ut = mb["te_targets"]["Successive"]

        seen_v_blk = prebuild_seen_blocks(seen_v, inf_v["n_users"], b_q)
        seen_t_blk = prebuild_seen_blocks(seen_t, inf_t["n_users"], b_q)
        X_pos_v = {f"pos|{l}": build_X_pos(inf_v, n_i, ti) for l, ti in zip(POS_INF_CURVE_LABELS, POS_INF_CURVE_HORIZONS)}
        X_pos_t = {f"pos|{l}": build_X_pos(inf_t, n_i, ti) for l, ti in zip(POS_INF_CURVE_LABELS, POS_INF_CURVE_HORIZONS)}
        ch_pos_v = {k: prebuild_csr_chunks(xsp, b_q) for k, xsp in X_pos_v.items()}

        W_cv, W_ct = None, None
        pos_val_on_flat_cache = None
        W_te_cache = {}
        kn_out = {"train_only": {}, "both": {}}
        kn_micro = {"train_only": {}, "both": {}}
        kn_cfgs = {"train_only": {}, "both": {}}
        vecs_mac = {"train_only": {}, "both": {}}
        vecs_ev = {"train_only": {}, "both": {}}

        for kn, shape_list in [("Pure_Exp", [None]), ("ML_Exact", [0.30, 0.55, 0.80])]:
            b_tr, b_bo = (-1.0, None), (-1.0, None)
            for shp in shape_list:
                X_rt_v = {f"rt|{tau_lbl(tq)}": build_X_rt(inf_v, n_i, kn, tq, shp) for tq in tau_grid}
                ch_rt_v = {k: prebuild_csr_chunks(xsp, b_q) for k, xsp in X_rt_v.items()}
                X_all_v = {**X_pos_v, **X_rt_v}
                ch_all_v = {**ch_pos_v, **ch_rt_v}
                for t_tr in tau_grid:
                    is_flat = (t_tr is None)
                    if is_flat and W_cv is not None:
                        W_v = W_cv
                    else:
                        W_v = solve_W_fast(pre_val, n_i, reg, beta, eval_kernel_v11(pre_val["src_dt"], t_tr, kn, shp), scb=scb_v, w_tgt=wt_v)
                        if is_flat:
                            W_cv = W_v
                    W_vg = _upload_W_once(W_v, n_i)
                    if is_flat and pos_val_on_flat_cache is not None:
                        vr = eval_queries_fast(
                            W_v, n_i, X_rt_v, inf_v["test_target"], seen_csr=seen_v,
                            eval_masked=True, eval_unmasked=False, b_q=b_q,
                            seen_blocks_pre=seen_v_blk, chunks_pre=ch_rt_v, W_gpu_pre=W_vg,
                        )
                        for pl, sc in pos_val_on_flat_cache.items():
                            if sc > b_tr[0]:
                                b_tr = (sc, (t_tr, shp, pl))
                    else:
                        vr = eval_queries_fast(
                            W_v, n_i, X_all_v, inf_v["test_target"], seen_csr=seen_v,
                            eval_masked=True, eval_unmasked=False, b_q=b_q,
                            seen_blocks_pre=seen_v_blk, chunks_pre=ch_all_v, W_gpu_pre=W_vg,
                        )
                        flat_scores = {} if is_flat else None
                        for pl in POS_INF_CURVE_LABELS:
                            v_mac = aggregate_macro_by_user(vr[f"pos|{pl}"]["masked"][1], inf_v["user_ids"], n_uv)
                            sc = float(np.mean(v_mac))
                            if flat_scores is not None:
                                flat_scores[pl] = sc
                            if sc > b_tr[0]:
                                b_tr = (sc, (t_tr, shp, pl))
                        if is_flat:
                            pos_val_on_flat_cache = flat_scores
                    for qk in X_rt_v.keys():
                        tqs = qk.split("|")[1]
                        tqv = None if tqs == "inf" else float(tqs)
                        v_mac = aggregate_macro_by_user(vr[qk]["masked"][1], inf_v["user_ids"], n_uv)
                        sc = float(np.mean(v_mac))
                        if sc > b_bo[0]:
                            b_bo = (sc, (t_tr, shp, tqv, qk))
                    del W_vg
                    if not is_flat:
                        del W_v

            # Deduplicated test solves for tr and bo
            for rnm, cfg in (("train_only", b_tr[1]), ("both", b_bo[1])):
                t_tr, shp = cfg[0], cfg[1]
                is_flat = (t_tr is None)
                ckey = ("flat",) if is_flat else (kn, t_tr, shp)
                if is_flat and W_ct is not None:
                    W_t = W_ct
                elif ckey in W_te_cache:
                    W_t = W_te_cache[ckey]
                else:
                    W_t = solve_W_fast(pre_te, n_i, reg, beta, eval_kernel_v11(pre_te["src_dt"], t_tr, kn, shp), scb=scb_t, w_tgt=wt_t)
                    if is_flat:
                        W_ct = W_t
                    else:
                        W_te_cache[ckey] = W_t
                X_q = {"q": X_pos_t[f"pos|{cfg[2]}"]} if rnm == "train_only" else {"q": build_X_rt(inf_t, n_i, kn, cfg[2], shp)}
                W_tg = _upload_W_once(W_t, n_i)
                tr = eval_queries_fast(
                    W_t, n_i, X_q, inf_t["test_target"], seen_csr=seen_t,
                    eval_masked=True, eval_unmasked=False, b_q=b_q,
                    seen_blocks_pre=seen_t_blk, W_gpu_pre=W_tg,
                )
                del W_tg
                ev_vec = tr["q"]["masked"][1]
                mac_vec = aggregate_macro_by_user(ev_vec, inf_t["user_ids"], n_ut)
                kn_out[rnm][kn] = round(float(np.mean(mac_vec)), 4)
                kn_micro[rnm][kn] = round(float(np.mean(ev_vec)), 4)
                vecs_mac[rnm][kn] = mac_vec
                vecs_ev[rnm][kn] = ev_vec
                kn_cfgs[rnm][kn] = [t_tr, cfg[2]] if kn == "Pure_Exp" else [t_tr, shp, cfg[2]]
            W_te_cache.clear()

        # Positional-Only (6x6 aligned grid)
        b_po = (-1.0, None)
        X_pt_v = {f"pos|{l}": X_pos_v[f"pos|{l}"] for l in POS_INF_TUNE_LABELS}
        ch_pt_v = {f"pos|{l}": ch_pos_v[f"pos|{l}"] for l in POS_INF_TUNE_LABELS}
        for pl_tr, pv_tr in zip(POS_TR_LABELS, POS_TR_HORIZONS):
            if pv_tr is None and W_cv is not None:
                W_pv = W_cv
            else:
                wpv = np.ones_like(pre_val["src_pos"], dtype=np.float32) if pv_tr is None else np.exp(-pre_val["src_pos"] / float(pv_tr)).astype(np.float32)
                W_pv = solve_W_fast(pre_val, n_i, reg, beta, wpv, scb=scb_v, w_tgt=wt_v)
            W_pvg = _upload_W_once(W_pv, n_i)
            vrp = eval_queries_fast(
                W_pv, n_i, X_pt_v, inf_v["test_target"], seen_csr=seen_v,
                eval_masked=True, eval_unmasked=False, b_q=b_q,
                seen_blocks_pre=seen_v_blk, chunks_pre=ch_pt_v, W_gpu_pre=W_pvg,
            )
            for pl in POS_INF_TUNE_LABELS:
                v_mac = aggregate_macro_by_user(vrp[f"pos|{pl}"]["masked"][1], inf_v["user_ids"], n_uv)
                sc = float(np.mean(v_mac))
                if sc > b_po[0]:
                    b_po = (sc, (pl_tr, pl))
            del W_pvg
            if pv_tr is not None:
                del W_pv

        pv_te = None if b_po[1][0] == "inf" else float(b_po[1][0])
        if pv_te is None and W_ct is not None:
            W_pt = W_ct
        else:
            wpt = np.ones_like(pre_te["src_pos"], dtype=np.float32) if pv_te is None else np.exp(-pre_te["src_pos"] / pv_te).astype(np.float32)
            W_pt = solve_W_fast(pre_te, n_i, reg, beta, wpt, scb=scb_t, w_tgt=wt_t)
        W_ptg = _upload_W_once(W_pt, n_i)
        trp = eval_queries_fast(
            W_pt, n_i, {"q": X_pos_t[f"pos|{b_po[1][1]}"]}, inf_t["test_target"], seen_csr=seen_t,
            eval_masked=True, eval_unmasked=False, b_q=b_q,
            seen_blocks_pre=seen_t_blk, W_gpu_pre=W_ptg,
        )
        del W_ptg
        if pv_te is not None:
            del W_pt
        del W_cv, W_ct

        po_ev = trp["q"]["masked"][1]
        po_mac = aggregate_macro_by_user(po_ev, inf_t["user_ids"], n_ut)
        po_n10 = round(float(np.mean(po_mac)), 4)

        st_tr = paired_stats_v11(vecs_mac["train_only"]["ML_Exact"], vecs_mac["train_only"]["Pure_Exp"], n_boot=2000)
        st_bo = paired_stats_v11(vecs_mac["both"]["ML_Exact"], vecs_mac["both"]["Pure_Exp"], n_boot=2000)
        st_po = paired_stats_v11(po_mac, vecs_mac["both"]["ML_Exact"], n_boot=2000)
        gb_bo = _gap_bucket_stats(vecs_ev["both"]["ML_Exact"], vecs_ev["both"]["Pure_Exp"], inf_t["gaps_days"])

        res_ord[oname] = {
            "tr_Exp": kn_out["train_only"]["Pure_Exp"],
            "tr_ML": kn_out["train_only"]["ML_Exact"],
            "tr_diff": round(st_tr["abs_diff"], 4),
            "tr_p": float(st_tr["p_ttest"]),
            "tr_Exp_micro": kn_micro["train_only"]["Pure_Exp"],
            "tr_ML_micro": kn_micro["train_only"]["ML_Exact"],
            "bo_Exp": kn_out["both"]["Pure_Exp"],
            "bo_ML": kn_out["both"]["ML_Exact"],
            "bo_diff": round(st_bo["abs_diff"], 4),
            "bo_p": float(st_bo["p_ttest"]),
            "bo_Exp_micro": kn_micro["both"]["Pure_Exp"],
            "bo_ML_micro": kn_micro["both"]["ML_Exact"],
            "Pos_Only": po_n10,
            "Pos_minus_BothML": round(st_po["abs_diff"], 4),
            "Pos_p": float(st_po["p_ttest"]),
            "gap_buckets_both": gb_bo,
            "lt1d_bo_diff": gb_bo["<1d"].get("diff_pp"),
            "lt1d_n": gb_bo["<1d"].get("n"),
            "tr_Exp_cfg": kn_cfgs["train_only"]["Pure_Exp"],
            "tr_ML_cfg": kn_cfgs["train_only"]["ML_Exact"],
            "bo_Exp_cfg": kn_cfgs["both"]["Pure_Exp"],
            "bo_ML_cfg": kn_cfgs["both"]["ML_Exact"],
            "pos_cfg": list(b_po[1]),
            "elapsed_sec": round(time.time() - to0, 1),
        }
        print(
            f"    [{ds_name:14s} Succ {oname:11s}] "
            f"Tr E={kn_out['train_only']['Pure_Exp']:.2f} M={kn_out['train_only']['ML_Exact']:.2f} (d={st_tr['abs_diff']:+.3f}, p={st_tr['p_ttest']:.2g}) | "
            f"Bo E={kn_out['both']['Pure_Exp']:.2f} M={kn_out['both']['ML_Exact']:.2f} (d={st_bo['abs_diff']:+.3f}, p={st_bo['p_ttest']:.2g}) | "
            f"Pos={po_n10:.2f} (Pos-ML={st_po['abs_diff']:+.3f}) | <1d={gb_bo['<1d'].get('diff_pp')} | {time.time()-to0:.1f}s",
            flush=True,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rands = [res_ord[k] for k in ("rand_101", "rand_202", "rand_303")]
    lt1d_vals = [r["lt1d_bo_diff"] for r in rands if r["lt1d_bo_diff"] is not None]
    summary = {
        "rand_tr_Exp_mean": round(float(np.mean([r["tr_Exp"] for r in rands])), 4),
        "rand_tr_ML_mean": round(float(np.mean([r["tr_ML"] for r in rands])), 4),
        "rand_tr_diff_mean": round(float(np.mean([r["tr_diff"] for r in rands])), 4),
        "rand_tr_diff_sd": round(float(np.std([r["tr_diff"] for r in rands], ddof=1)), 4),
        "rand_bo_Exp_mean": round(float(np.mean([r["bo_Exp"] for r in rands])), 4),
        "rand_bo_ML_mean": round(float(np.mean([r["bo_ML"] for r in rands])), 4),
        "rand_bo_diff_mean": round(float(np.mean([r["bo_diff"] for r in rands])), 4),
        "rand_bo_diff_sd": round(float(np.std([r["bo_diff"] for r in rands], ddof=1)), 4),
        "rand_bo_micro_diff_mean": round(float(np.mean([r["bo_ML_micro"] - r["bo_Exp_micro"] for r in rands])), 4),
        "rand_Pos_Only_mean": round(float(np.mean([r["Pos_Only"] for r in rands])), 4),
        "rand_Pos_minus_BothML_mean": round(float(np.mean([r["Pos_minus_BothML"] for r in rands])), 4),
        "rand_Pos_minus_BothML_sd": round(float(np.std([r["Pos_minus_BothML"] for r in rands], ddof=1)), 4),
        "rand_lt1d_bo_diff_mean": round(float(np.mean(lt1d_vals)), 4) if lt1d_vals else None,
        "rand_lt1d_bo_diff_sd": round(float(np.std(lt1d_vals, ddof=1)), 4) if len(lt1d_vals) > 1 else None,
        "elapsed_total_sec": round(time.time() - t0, 1),
    }
    print(
        f"  [SUMMARY {ds_name:14s} Succ Ties] "
        f"Orig Tr/Bo={res_ord['orig']['tr_diff']:+.3f}/{res_ord['orig']['bo_diff']:+.3f} | "
        f"Rand Tr={summary['rand_tr_diff_mean']:+.3f}+/-{summary['rand_tr_diff_sd']:.3f} "
        f"Bo={summary['rand_bo_diff_mean']:+.3f}+/-{summary['rand_bo_diff_sd']:.3f} | "
        f"Pos-ML={summary['rand_Pos_minus_BothML_mean']:+.3f} | <1d={summary['rand_lt1d_bo_diff_mean']}",
        flush=True,
    )
    return {"by_order": res_ord, "summary": summary}


def main():
    t_all = time.time()
    ra_8k = json.loads((RES_DIR / "route_a_tale_8kernels_results.json").read_text(encoding="utf-8"))
    v12 = json.loads((RES_DIR / "v12_audit_and_sensitivity_results.json").read_text(encoding="utf-8"))

    out = {
        "protocol": "V13 Successive-Target Same-Timestamp Tie-Order Sensitivity + B3 Lag Quantiles + B4 KuaiRec Temporal Profile",
        "b3_lag_quantiles": {},
        "b4_kuairec_temporal_profile": {},
        "a3b_successive_tie_sensitivity": {},
    }

    if OUT_PATH.exists():
        prev = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        if prev.get("b3_lag_quantiles") and prev.get("b4_kuairec_temporal_profile"):
            out["b3_lag_quantiles"] = prev["b3_lag_quantiles"]
            out["b4_kuairec_temporal_profile"] = prev["b4_kuairec_temporal_profile"]
            out["a3b_successive_tie_sensitivity"] = prev.get("a3b_successive_tie_sensitivity", {})
            print("=== Reusing cached B3/B4 stats from v13_audit_results.json ===", flush=True)
    if not out["b3_lag_quantiles"]:
        print("=== Computing B3 Lag Quantiles & B4 KuaiRec Timestamp Profile ===", flush=True)
        lag_q, kuai_dist = compute_b3_lag_quantiles_and_b4_kuairec()
        out["b3_lag_quantiles"] = lag_q
        out["b4_kuairec_temporal_profile"] = kuai_dist
        print("  KuaiRec profile:", kuai_dist, flush=True)
        OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== Running A3(b) Successive Tie-Breaking Sensitivity (4 High-Tie Benchmarks) ===", flush=True)
    for ds_name in HIGH_TIE_DATASETS:
        if ds_name in out["a3b_successive_tie_sensitivity"]:
            print(f"--- Skipping {ds_name} (already cached) ---", flush=True)
            continue
        print(f"\n--- {ds_name} ---", flush=True)
        base_cfg = ra_8k[ds_name]["base_tale_cfg"]
        v12_ds_succ = v12["n1_multi_target"][ds_name]["Successive"]
        out["a3b_successive_tie_sensitivity"][ds_name] = run_successive_ties_dataset(ds_name, base_cfg, v12_ds_succ)
        out["total_elapsed_sec"] = round(time.time() - t_all, 1)
        OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\nALL V13 AUDIT EXPERIMENTS COMPLETED in {time.time() - t_all:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
