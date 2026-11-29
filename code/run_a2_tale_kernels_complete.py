import os
import gc
import time
import json
import argparse
import numpy as np
import scipy.sparse as sp
from scipy.linalg import lapack
import torch

from core import (
    P0_RES_DIR,
    ALL_DATASET_PATHS,
    FINE_TS_DATASETS,
    eval_temporal_kernel,
    damped_osc_factor,
    load_dataset,
    build_val_sequences,
    paired_stat_test,
    holm_correction,
    _csr_to_torch_gpu,
)
from run_e1_closed_form import (
    compute_causal_trend_counts,
    run_slist_official,
    run_swalk,
    run_bspm_turbocf,
    run_time_itemknn_and_stan,
)


def hybrid_gpu_chol_cpu_inv(G):
    """
    Fast exact SPD inversion for large catalogs (13k < |I| <= 22k) on 4GB VRAM GPUs:
      1. In-place GPU Cholesky factorization L = chol(G) (~0.8s, peak ~2.9GB)
      2. CPU LAPACK spotri on F-contiguous transpose L.T (~10s)
      3. Cache-friendly block symmetrization (~0.15s, zero 2.7GB index allocation)
    Exact to ~1.8e-6 in float32.
    """
    n = G.shape[0]
    if torch.cuda.is_available() and n <= 22000:
        Gt = torch.from_numpy(G).cuda()
        torch.linalg.cholesky(Gt, out=Gt)
        L_c = Gt.cpu().numpy()
        del Gt
        torch.cuda.empty_cache()
        P_f, info = lapack.spotri(L_c.T, lower=False, overwrite_c=True)
        if info != 0:
            raise RuntimeError(f"lapack.spotri failed with info={info}")
        P = P_f.T
        blk = 2048
        for i in range(0, n, blk):
            i1 = min(n, i + blk)
            if i1 < n:
                P[i:i1, i1:] = P[i1:, i:i1].T
            sub = P[i:i1, i:i1]
            ti, tj = np.triu_indices(i1 - i, 1)
            sub[ti, tj] = sub[tj, ti]
        return P
    else:
        c_f, _ = lapack.spotrf(G, lower=False, clean=False, overwrite_a=True)
        P, _ = lapack.spotri(c_f, lower=False, overwrite_c=True)
        blk = 2048
        for i in range(0, n, blk):
            i1 = min(n, i + blk)
            if i1 < n:
                P[i1:, i:i1] = P[i:i1, i1:].T
            sub = P[i:i1, i:i1]
            ti, tj = np.tril_indices(i1 - i, -1)
            sub[ti, tj] = sub[tj, ti]
        return P


def preextract_tale_pairs(sequences, max_seq_len, trend_counts):
    """Pre-extract invariant single-target training pairs once per dataset split."""
    src_rows, src_cols, src_dt, src_cnt = [], [], [], []
    tgt_rows, tgt_cols, tgt_cnt = [], [], []
    idx_count = 0
    for u, seq in enumerate(sequences):
        tr = seq[:-1]
        cnts = trend_counts[u]
        if len(tr) > max_seq_len:
            tr = tr[-max_seq_len:]
            cnts = cnts[-max_seq_len:]
        m = len(tr)
        if m < 2:
            continue
        ts = np.array([x[0] for x in tr], dtype=np.float64) / 86400.0
        its = np.array([x[1] for x in tr], dtype=np.int32)
        for j in range(m - 1):
            t_tgt = ts[j + 1]
            n_src = j + 1
            src_rows.append(np.full(n_src, idx_count, dtype=np.int32))
            src_cols.append(its[:n_src])
            src_dt.append(np.maximum(0.0, t_tgt - ts[:n_src]))
            src_cnt.append(cnts[:n_src])
            tgt_rows.append(idx_count)
            tgt_cols.append(its[j + 1])
            tgt_cnt.append(cnts[j + 1])
            idx_count += 1
    return {
        "src_rows": np.concatenate(src_rows),
        "src_cols": np.concatenate(src_cols),
        "src_dt": np.concatenate(src_dt),
        "src_cnt": np.concatenate(src_cnt),
        "tgt_rows": np.asarray(tgt_rows, dtype=np.int32),
        "tgt_cols": np.asarray(tgt_cols, dtype=np.int32),
        "tgt_cnt": np.asarray(tgt_cnt, dtype=np.float64),
        "idx_count": idx_count,
    }


def run_tale_kernel_unified(
    sequences,
    num_items,
    max_seq_len,
    reg_weight,
    tau_train,
    kernel_name,
    k_param,
    beta,
    tau_inf,
    trend_counts,
    eval_unmasked=False,
    osc_cfg=None,
    batch_u=3000,
    pre=None,
):
    """
    Unified Official TALE Single-Target + Causal Trend-Aware backbone supporting:
      - Any temporal kernel in eval_temporal_kernel
      - Optional periodic modulation osc_cfg = {periods, betas, kappa, envelope_only}
      - Simultaneous evaluation of mask_seen=True AND (optionally) mask_seen=False
        from ONE single Gram Cholesky inversion!
    Strictly leakage-free at inference (positional decay only, zero target_ts leakage).
    """
    t0 = time.time()
    n_users = len(sequences)
    if pre is None:
        pre = preextract_tale_pairs(sequences, max_seq_len, trend_counts)
    src_rows, src_cols, src_dt, src_cnt = pre["src_rows"], pre["src_cols"], pre["src_dt"], pre["src_cnt"]
    tgt_rows, tgt_cols, tgt_cnt, idx_count = pre["tgt_rows"], pre["tgt_cols"], pre["tgt_cnt"], pre["idx_count"]

    w_src = eval_temporal_kernel(src_dt, tau_train, kernel_name, k_param)
    if osc_cfg is not None:
        w_src = w_src * damped_osc_factor(
            src_dt,
            osc_cfg["periods"],
            osc_cfg["betas"],
            kappa=osc_cfg.get("kappa", 2.5),
            envelope_only=osc_cfg.get("envelope_only", False),
        )
    if abs(beta) > 1e-12:
        w_src = w_src * np.power(src_cnt, beta)
        w_tgt = np.power(tgt_cnt, beta)
    else:
        w_tgt = np.ones_like(tgt_cnt)

    S = sp.csr_matrix((w_src.astype(np.float32), (src_rows, src_cols)), shape=(idx_count, num_items), dtype=np.float32)
    T = sp.csr_matrix((w_tgt.astype(np.float32), (tgt_rows, tgt_cols)), shape=(idx_count, num_items), dtype=np.float32)

    G = (S.T @ S).toarray()
    G[np.arange(num_items), np.arange(num_items)] += np.float32(reg_weight)
    K_sp = (S.T @ T).tocsr()
    del S, T

    use_full_gpu_inv = torch.cuda.is_available() and num_items <= 13000
    use_gpu_eval = torch.cuda.is_available() and num_items <= 22000
    if use_full_gpu_inv:
        G_t = torch.from_numpy(G).to(device="cuda", dtype=torch.float32)
        del G
        L_t = torch.linalg.cholesky(G_t)
        del G_t
        P_g = torch.cholesky_inverse(L_t)
        del L_t
        P = None
    else:
        P = hybrid_gpu_chol_cpu_inv(G)
        del G
        if use_gpu_eval:
            P_g = torch.from_numpy(P).to(device="cuda", dtype=torch.float32)
            del P
            P = None
        else:
            P_g = None

    # Build leakage-free inference matrix X_inf
    inf_u, inf_i, inf_w = [], [], []
    test_target = np.zeros(n_users, dtype=np.int32)
    seen_sets = []
    for u, seq in enumerate(sequences):
        tr = seq[:-1]
        test_target[u] = seq[-1][1]
        seen_sets.append(set(x[1] for x in tr))
        if len(tr) > max_seq_len:
            tr = tr[-max_seq_len:]
        m = len(tr)
        pos = np.arange(m - 1, -1, -1, dtype=np.float64)
        w = np.exp(-pos / max(tau_inf, 1e-9))
        if osc_cfg is not None:
            ts_tr = np.array([x[0] for x in tr], dtype=np.float64) / 86400.0
            dt_q = np.maximum(0.0, ts_tr[-1] - ts_tr)
            w = w * damped_osc_factor(
                dt_q,
                osc_cfg["periods"],
                osc_cfg["betas"],
                kappa=osc_cfg.get("kappa", 2.5),
                envelope_only=osc_cfg.get("envelope_only", False),
            )
        inf_u.append(np.full(m, u, dtype=np.int32))
        inf_i.append(np.array([x[1] for x in tr], dtype=np.int32))
        inf_w.append(w.astype(np.float32))

    X_inf = sp.csr_matrix(
        (np.concatenate(inf_w), (np.concatenate(inf_u), np.concatenate(inf_i))),
        shape=(n_users, num_items),
        dtype=np.float32,
    )

    def init_bufs():
        return (
            np.zeros(n_users, dtype=np.float64),
            np.zeros(n_users, dtype=np.float64),
            np.zeros(n_users, dtype=np.float64),
            np.zeros(n_users, dtype=np.float64),
        )

    m_r10, m_n10, m_r20, m_n20 = init_bufs()
    u_r10, u_n10, u_r20, u_n20 = init_bufs() if eval_unmasked else (None, None, None, None)

    KT_g = _csr_to_torch_gpu(K_sp.T) if torch.cuda.is_available() else None
    b_u = 1000 if num_items > 13000 else 3000
    for u0 in range(0, n_users, b_u):
        u1 = min(n_users, u0 + b_u)
        tgt_sub = test_target[u0:u1, None]

        if torch.cuda.is_available():
            if P_g is not None:
                Xb_g = _csr_to_torch_gpu(X_inf[u0:u1])
                XP_g = torch.sparse.mm(Xb_g, P_g)
                del Xb_g
            else:
                XP_g = torch.from_numpy((X_inf[u0:u1] @ P).astype(np.float32, copy=False)).to("cuda")
            sub_g = torch.sparse.mm(KT_g, XP_g.T).T.contiguous()
            del XP_g

            if eval_unmasked:
                _, topk_u = torch.topk(sub_g, 20, dim=1)
                st_u = topk_u.cpu().numpy()
                del topk_u
                h10 = st_u[:, :10] == tgt_sub
                u_r10[u0:u1] = np.any(h10, axis=1).astype(np.float64) * 100.0
                r10 = np.where(h10)
                u_n10[u0 + r10[0]] = (1.0 / np.log2(r10[1] + 2.0)) * 100.0
                h20 = st_u[:, :20] == tgt_sub
                u_r20[u0:u1] = np.any(h20, axis=1).astype(np.float64) * 100.0
                r20 = np.where(h20)
                u_n20[u0 + r20[0]] = (1.0 / np.log2(r20[1] + 2.0)) * 100.0

            mr, mc = [], []
            for u in range(u0, u1):
                ss = seen_sets[u]
                if ss:
                    mr.extend([u - u0] * len(ss))
                    mc.extend(ss)
            if mr:
                sub_g[torch.tensor(mr, device="cuda", dtype=torch.long), torch.tensor(mc, device="cuda", dtype=torch.long)] = -1e9
            _, topk_m = torch.topk(sub_g, 20, dim=1)
            st_m = topk_m.cpu().numpy()
            del sub_g, topk_m
        else:
            sub_s = (K_sp.T.tocsr() @ (X_inf[u0:u1] @ P).T).T.astype(np.float32, copy=False)
            if eval_unmasked:
                ti = np.argpartition(-sub_s, 20, axis=1)[:, :20]
                ri = np.arange(u1 - u0)[:, None]
                st_u = ti[ri, np.argsort(-sub_s[ri, ti], axis=1)]
                h10 = st_u[:, :10] == tgt_sub
                u_r10[u0:u1] = np.any(h10, axis=1).astype(np.float64) * 100.0
                r10 = np.where(h10)
                u_n10[u0 + r10[0]] = (1.0 / np.log2(r10[1] + 2.0)) * 100.0
                h20 = st_u[:, :20] == tgt_sub
                u_r20[u0:u1] = np.any(h20, axis=1).astype(np.float64) * 100.0
                r20 = np.where(h20)
                u_n20[u0 + r20[0]] = (1.0 / np.log2(r20[1] + 2.0)) * 100.0
            for u in range(u0, u1):
                sub_s[u - u0, list(seen_sets[u])] = -1e9
            ti = np.argpartition(-sub_s, 20, axis=1)[:, :20]
            ri = np.arange(u1 - u0)[:, None]
            st_m = ti[ri, np.argsort(-sub_s[ri, ti], axis=1)]

        h10 = st_m[:, :10] == tgt_sub
        m_r10[u0:u1] = np.any(h10, axis=1).astype(np.float64) * 100.0
        r10 = np.where(h10)
        m_n10[u0 + r10[0]] = (1.0 / np.log2(r10[1] + 2.0)) * 100.0
        h20 = st_m[:, :20] == tgt_sub
        m_r20[u0:u1] = np.any(h20, axis=1).astype(np.float64) * 100.0
        r20 = np.where(h20)
        m_n20[u0 + r20[0]] = (1.0 / np.log2(r20[1] + 2.0)) * 100.0

    del P, P_g, KT_g, K_sp
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    tot_t = round(time.time() - t0, 3)

    masked_res = {
        "time_sec": tot_t,
        "Recall@10": round(float(np.mean(m_r10)), 4),
        "NDCG@10": round(float(np.mean(m_n10)), 4),
        "Recall@20": round(float(np.mean(m_r20)), 4),
        "NDCG@20": round(float(np.mean(m_n20)), 4),
    }
    masked_uv = {"Recall@10": m_r10, "NDCG@10": m_n10, "Recall@20": m_r20, "NDCG@20": m_n20}
    if not eval_unmasked:
        return masked_res, masked_uv, None, None
    unmasked_res = {
        "time_sec": tot_t,
        "Recall@10": round(float(np.mean(u_r10)), 4),
        "NDCG@10": round(float(np.mean(u_n10)), 4),
        "Recall@20": round(float(np.mean(u_r20)), 4),
        "NDCG@20": round(float(np.mean(u_n20)), 4),
    }
    unmasked_uv = {"Recall@10": u_r10, "NDCG@10": u_n10, "Recall@20": u_r20, "NDCG@20": u_n20}
    return masked_res, masked_uv, unmasked_res, unmasked_uv


# Unified 8-kernel equal-budget grid for Official TALE Single-Target framework
TALE_8KERNELS = {
    "Pure_Exp":        [None],
    "TALE_Clipped":    [0.05, 0.20, 0.40],
    "Simple_PowerLaw": [0.35, 0.65, 1.00],
    "Stretched_Exp":   [0.30, 0.55, 0.80],
    "Log_Decay":       [0.50, 1.00, 2.00],
    "Multi_Exp_K4":    [0.30, 0.55, 0.80],
    "Multi_Exp_K8":    [0.30, 0.55, 0.80],
    "ML_Exact":        [0.30, 0.55, 0.80],
}


def run_dataset_route_a(ds_name, e1_cf_ref):
    print("\n" + "=" * 76)
    print(f"ROUTE A CORE: OFFICIAL TALE x 8 KERNELS ON {ds_name}")
    print("=" * 76, flush=True)
    seqs, n_u, n_i = load_dataset(ds_name)
    val_seqs = build_val_sequences(seqs)
    is_fine = ds_name in FINE_TS_DATASETS
    eval_unmasked = ds_name in ("KuaiRec", "Foursquare-TKY", "Gowalla")
    print(f"  Users={n_u:,}, Items={n_i:,}, Interactions={sum(len(s) for s in seqs):,}, UnmaskedEval={eval_unmasked}", flush=True)

    # Compute median positive gap tau0 on training
    pos_g = []
    for s in seqs:
        ts = np.array([x[0] for x in s[:-1]], dtype=np.float64) / 86400.0
        d = np.diff(ts)
        d = d[d > 0]
        if len(d) > 0:
            pos_g.append(d)
    tau0 = max(float(np.median(np.concatenate(pos_g))), 1e-4)

    win_days = 14.0 if is_fine else 180.0
    tc_val = compute_causal_trend_counts(val_seqs, window_days=win_days)
    tc_te = compute_causal_trend_counts(seqs, window_days=win_days)
    pre_val = preextract_tale_pairs(val_seqs, 50, tc_val)
    pre_te = preextract_tale_pairs(seqs, 50, tc_te)

    # Select/reuse TALE backbone structural params (reg, beta, tau_inf)
    if ds_name in e1_cf_ref and "TALE_Official" in e1_cf_ref[ds_name]:
        cfg0 = e1_cf_ref[ds_name]["TALE_Official"]["best_cfg"]
        reg, beta, tau_inf = cfg0["reg_weight"], cfg0["beta"], cfg0["tau_inf"]
    else:
        # Quick Val selection of (reg, beta, tau_inf) for new E8 datasets (Foursquare-TKY / Gowalla)
        best_v, best_base = -1.0, (200.0, -0.05, 3.0)
        for rg in (100.0, 300.0):
            for bt in (-0.01, -0.15):
                for ti in (2.0, 5.0):
                    mv, _, _, _ = run_tale_kernel_unified(val_seqs, n_i, 50, rg, max(tau0 * 3.0, 0.1), "TALE_Clipped", 0.2, bt, ti, tc_val, eval_unmasked=False, pre=pre_val)
                    if mv["NDCG@10"] > best_v:
                        best_v, best_base = mv["NDCG@10"], (rg, bt, ti)
        reg, beta, tau_inf = best_base
        print(f"  [E8 TALE Base Selected on Val]: reg={reg}, beta={beta}, tau_inf={tau_inf} (val N@10={best_v:.3f})", flush=True)

    # Scale grid (100% equal budget for every kernel across all 7 datasets!)
    if is_fine:
        if ds_name == "MovieLens-1M":
            tau_cands = [tau0, tau0 * 5.0, 0.05]
        else:
            tau_cands = [max(tau0, 0.05), 0.5, 2.5]
    else:
        tau_cands = [0.5, 10.0, 100.0]

    res_masked, uv_masked = {}, {}
    res_unmasked, uv_unmasked = {}, {}

    for kn, pars in TALE_8KERNELS.items():
        scales_use = tau_cands if kn != "Pure_Exp" else (tau_cands + ([50.0] if is_fine else [300.0]))
        best_v_m, best_c_m = -1.0, None
        best_v_u, best_c_u = -1.0, None
        for tt in scales_use:
            for p in pars:
                mv, _, mvu, _ = run_tale_kernel_unified(
                    val_seqs, n_i, 50, reg, tt, kn, p, beta, tau_inf, tc_val, eval_unmasked=eval_unmasked, pre=pre_val
                )
                if mv["NDCG@10"] > best_v_m:
                    best_v_m, best_c_m = mv["NDCG@10"], (tt, p)
                if eval_unmasked and mvu["NDCG@10"] > best_v_u:
                    best_v_u, best_c_u = mvu["NDCG@10"], (tt, p)

        mt, uvt, mtu, uvtu = run_tale_kernel_unified(
            seqs, n_i, 50, reg, best_c_m[0], kn, best_c_m[1], beta, tau_inf, tc_te, eval_unmasked=eval_unmasked, pre=pre_te
        )
        mt["best_cfg"] = {"tau_train": best_c_m[0], "param": best_c_m[1]}
        mt["val_NDCG10"] = round(best_v_m, 4)
        res_masked[kn] = mt
        uv_masked[kn] = uvt

        if eval_unmasked:
            if best_c_u != best_c_m:
                _, _, mtu, uvtu = run_tale_kernel_unified(
                    seqs, n_i, 50, reg, best_c_u[0], kn, best_c_u[1], beta, tau_inf, tc_te, eval_unmasked=True, pre=pre_te
                )
            mtu["best_cfg"] = {"tau_train": best_c_u[0], "param": best_c_u[1]}
            mtu["val_NDCG10"] = round(best_v_u, 4)
            res_unmasked[kn] = mtu
            uv_unmasked[kn] = uvtu
            print(
                f"  TALE+{kn:15s} | Masked N@10={mt['NDCG@10']:6.3f} (R@10={mt['Recall@10']:6.3f}) | "
                f"Unmasked N@10={mtu['NDCG@10']:6.3f} (R@10={mtu['Recall@10']:6.3f})",
                flush=True,
            )
        else:
            print(
                f"  TALE+{kn:15s} | Masked N@10={mt['NDCG@10']:6.3f} (R@10={mt['Recall@10']:6.3f}, R@20={mt['Recall@20']:6.3f}) | cfg={best_c_m}",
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
        p_h = holm_correction(p_raw)
        for kn in st:
            st[kn]["p_wilcoxon_holm"] = p_h[kn]
        return st

    stats_m = make_stats(uv_masked)
    print("  [Wilcoxon+Holm (Masked): ML_Exact vs rivals]:")
    for kn in ("Pure_Exp", "TALE_Clipped", "Simple_PowerLaw", "Stretched_Exp", "Log_Decay", "Multi_Exp_K8"):
        s = stats_m[kn]
        print(f"    vs {kn:15s}: diff={s['abs_diff']:+.4f} ({s['rel_diff_pct']:+.2f}%) | 95%CI={s['ci95_abs']} | p_W={s['p_wilcoxon']:.2e} | p_Holm={s['p_wilcoxon_holm']:.2e}", flush=True)

    stats_u = make_stats(uv_unmasked) if eval_unmasked else None
    if eval_unmasked:
        print("  [Wilcoxon+Holm (Unmasked Repeat-Consumption): ML_Exact vs rivals]:")
        for kn in ("Pure_Exp", "TALE_Clipped", "Simple_PowerLaw", "Stretched_Exp", "Log_Decay"):
            s = stats_u[kn]
            print(f"    vs {kn:15s}: diff={s['abs_diff']:+.4f} ({s['rel_diff_pct']:+.2f}%) | 95%CI={s['ci95_abs']} | p_W={s['p_wilcoxon']:.2e} | p_Holm={s['p_wilcoxon_holm']:.2e}", flush=True)

    out_ds = {
        "base_tale_cfg": {"reg_weight": reg, "beta": beta, "tau_inf": tau_inf, "window_days": win_days, "tau0": tau0},
        "masked_results": res_masked,
        "masked_stats_ML_vs_rivals": stats_m,
        "unmasked_results": res_unmasked if eval_unmasked else None,
        "unmasked_stats_ML_vs_rivals": stats_u,
    }

    # On Foursquare-TKY (true second-level circadian/weekly mobility!), run E3 periodic control on TALE+ML_Exact!
    if ds_name == "Foursquare-TKY":
        print("\n  --- Bonus E3 Periodic Control on Foursquare-TKY (True Second-Level Mobility!) ---", flush=True)
        ml_c = res_masked["ML_Exact"]["best_cfg"]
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
        osc_m, osc_u, osc_uvm, osc_uvu = {}, {}, {}, {}
        for oname, ocfg in osc_variants.items():
            mm, uvm, mu, uvu = run_tale_kernel_unified(
                seqs, n_i, 50, reg, ml_c["tau_train"], "ML_Exact", ml_c["param"], beta, tau_inf, tc_te,
                eval_unmasked=True, osc_cfg=ocfg,
            )
            osc_m[oname], osc_u[oname] = mm, mu
            osc_uvm[oname], osc_uvu[oname] = uvm, uvu
            print(f"    {oname:16s} | Masked N@10={mm['NDCG@10']:6.3f} | Unmasked(Repeat) N@10={mu['NDCG@10']:6.3f}", flush=True)
        # Aggregate random periods
        osc_uvm["Random_Period_Avg3"] = {"NDCG@10": np.mean([osc_uvm[f"Random_Per_{k}"]["NDCG@10"] for k in (1, 2, 3)], axis=0)}
        osc_uvu["Random_Period_Avg3"] = {"NDCG@10": np.mean([osc_uvu[f"Random_Per_{k}"]["NDCG@10"] for k in (1, 2, 3)], axis=0)}
        st_osc_m = {c: paired_stat_test(osc_uvm["Full_Osc_1d_7d"]["NDCG@10"], osc_uvm[c]["NDCG@10"]) for c in ("No_Osc", "Envelope_Only", "Random_Period_Avg3")}
        st_osc_u = {c: paired_stat_test(osc_uvu["Full_Osc_1d_7d"]["NDCG@10"], osc_uvu[c]["NDCG@10"]) for c in ("No_Osc", "Envelope_Only", "Random_Period_Avg3")}
        for tag, sm in [("Masked", st_osc_m), ("Unmasked", st_osc_u)]:
            print(f"    [Foursquare-TKY Osc Stats ({tag})]:")
            for c, s in sm.items():
                print(f"      Full_Osc vs {c:18s}: diff={s['abs_diff']:+.4f} | 95%CI={s['ci95_abs']} | p_W={s['p_wilcoxon']:.2e}")
        out_ds["foursquare_osc_control"] = {
            "masked": osc_m,
            "unmasked": osc_u,
            "stats_masked": st_osc_m,
            "stats_unmasked": st_osc_u,
        }

    # For new E8 datasets (Foursquare-TKY / Gowalla), also run E1 closed-form baselines (Pop, GF-CF, EASE, SLIST, S-Walk)
    if ds_name in ("Foursquare-TKY", "Gowalla"):
        print(f"\n  --- E8 Closed-Form Baselines on {ds_name} ---", flush=True)
        from core import build_cf_features, invert_gram_fast, eval_cf_batched, evaluate_score_matrix
        feats_te = build_cf_features(seqs, n_i, W=15, H=35, use_target_tnow=False)
        cf_e8 = {}
        # Pop
        ones = np.ones_like(feats_te["prof_dt_tr"], dtype=np.float32)
        R = sp.csr_matrix((ones, (feats_te["prof_u"], feats_te["prof_i"])), shape=(n_u, n_i), dtype=np.float32)
        pop = np.asarray(R.sum(axis=0)).ravel()
        cf_e8["Pop"], _ = evaluate_score_matrix(np.tile(pop[None, :], (n_u, 1)), feats_te["test_target"], feats_te["seen_sets"], 0.01)
        cf_e8["GF-CF"], _ = run_bspm_turbocf(seqs, n_i, sharpen_w=0.0, power_p=0.5)
        cf_e8["BSPM"], _ = run_bspm_turbocf(seqs, n_i, sharpen_w=0.1, power_p=0.4)
        Pe, te_t = invert_gram_fast(ones, feats_te, 200.0)
        cf_e8["EASE"], _ = eval_cf_batched(Pe, te_t, ones, None, feats_te, d_mix=0.0, p_gam=0.0)
        del Pe; gc.collect()
        cf_e8["S-Walk"], _ = run_swalk(seqs, n_i, alpha_decay=4.0, beta_step=4.0, gamma_mix=0.5)
        cf_e8["SLIST_Official"], _ = run_slist_official(seqs, n_i, reg_weight=200.0, tau_pos=4.0, alpha_mix=0.7)
        for mk, mv in cf_e8.items():
            print(f"    {mk:15s} | R@10={mv['Recall@10']:6.3f} | N@10={mv['NDCG@10']:6.3f} | R@20={mv['Recall@20']:6.3f}", flush=True)
        out_ds["e8_closed_form_baselines"] = cf_e8

    return out_ds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["MovieLens-1M", "KuaiRec", "Amazon_Toys", "Amazon_Beauty", "Amazon_Sports", "Foursquare-TKY", "Gowalla"])
    args = parser.parse_args()

    e1_cf_ref = json.load(open(os.path.join(P0_RES_DIR, "e1_closed_form_results.json"), encoding="utf-8"))
    out_path = os.path.join(P0_RES_DIR, "route_a_tale_8kernels_results.json")
    all_out = {}
    if os.path.exists(out_path):
        try:
            all_out = json.load(open(out_path, encoding="utf-8"))
        except Exception:
            all_out = {}

    for ds in args.datasets:
        if ds not in ALL_DATASET_PATHS or not os.path.exists(ALL_DATASET_PATHS[ds]):
            print(f"[Skip] Dataset file not found for {ds}")
            continue
        if ds in all_out and "masked_results" in all_out[ds]:
            print(f"[Skip] {ds} already completed.")
            continue
        all_out[ds] = run_dataset_route_a(ds, e1_cf_ref)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_out, f, indent=2, ensure_ascii=False)
        print(f"  >>> Saved {ds} to {out_path}", flush=True)


if __name__ == "__main__":
    main()
