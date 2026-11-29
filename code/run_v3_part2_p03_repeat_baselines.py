import os
import gc
import time
import json
import math
import numpy as np
import scipy.sparse as sp
import torch

from core import (
    P0_RES_DIR,
    ALL_DATASET_PATHS,
    load_dataset,
    build_val_sequences,
    build_cf_features,
    invert_gram_fast,
    eval_cf_batched,
    evaluate_score_matrix,
    eval_temporal_kernel,
    paired_stat_test,
    holm_correction,
    _csr_to_torch_gpu,
)
from run_e1_closed_form import compute_causal_trend_counts
from run_a2_tale_kernels_complete import (
    hybrid_gpu_chol_cpu_inv,
    preextract_tale_pairs,
)


def score_metrics_from_matrix(sub_s, tgt_sub, seen_batch, mask_seen=True):
    """Evaluate top-10/20 Recall and NDCG on a score block (b, |I|)."""
    b = sub_s.shape[0]
    if mask_seen:
        sub_s = sub_s.copy()
        for idx, ss in enumerate(seen_batch):
            if ss:
                sub_s[idx, list(ss)] = -1e9
    top_idx = np.argpartition(-sub_s, 20, axis=1)[:, :20]
    r_idx = np.arange(b)[:, None]
    ord_idx = np.argsort(-sub_s[r_idx, top_idx], axis=1)
    sorted_top = top_idx[r_idx, ord_idx]
    h10 = sorted_top[:, :10] == tgt_sub
    rec10 = np.any(h10, axis=1).astype(np.float64) * 100.0
    ndcg10 = np.zeros(b, dtype=np.float64)
    r10 = np.where(h10)
    ndcg10[r10[0]] = (1.0 / np.log2(r10[1] + 2.0)) * 100.0
    h20 = sorted_top[:, :20] == tgt_sub
    rec20 = np.any(h20, axis=1).astype(np.float64) * 100.0
    ndcg20 = np.zeros(b, dtype=np.float64)
    r20 = np.where(h20)
    ndcg20[r20[0]] = (1.0 / np.log2(r20[1] + 2.0)) * 100.0
    return rec10, ndcg10, rec20, ndcg20


def pack_summary(r10, n10, r20, n20, t_sec):
    return (
        {
            "time_sec": round(float(t_sec), 3),
            "Recall@10": round(float(np.mean(r10)), 4),
            "NDCG@10": round(float(np.mean(n10)), 4),
            "Recall@20": round(float(np.mean(r20)), 4),
            "NDCG@20": round(float(np.mean(n20)), 4),
        },
        {"Recall@10": r10, "NDCG@10": n10, "Recall@20": r20, "NDCG@20": n20},
    )


def eval_closed_form_both_modes(sequences, num_items, batch_u=2000):
    """Evaluate Pop, GF-CF, BSPM, EASE, S-Walk, SLIST on BOTH Masked and Unmasked modes."""
    n_users = len(sequences)
    feats = build_cf_features(sequences, num_items, W=15, H=35, use_target_tnow=False)
    test_target = feats["test_target"]
    seen_sets = feats["seen_sets"]
    out = {}

    # 1. Pop
    t0 = time.time()
    pop_cnt = np.zeros(num_items, dtype=np.float32)
    for seq in sequences:
        for _, it in seq[:-1]:
            pop_cnt[it] += 1.0
    pop_mat = np.tile(pop_cnt[None, :], (n_users, 1))
    m_res, _ = evaluate_score_matrix(pop_mat, test_target, seen_sets, time.time() - t0, batch_u=batch_u, mask_seen=True)
    u_res, u_uv = evaluate_score_matrix(pop_mat, test_target, seen_sets, time.time() - t0, batch_u=batch_u, mask_seen=False)
    del pop_mat
    out["Pop"] = {"masked": m_res, "unmasked": u_res}

    # 2 & 3. GF-CF & BSPM (identical params as run_a2_tale_kernels_complete.py)
    for name, sw, pp in [("GF-CF", 0.0, 0.5), ("BSPM", 0.1, 0.4)]:
        t0 = time.time()
        u_r, u_c = [], []
        for u, seq in enumerate(sequences):
            uniq = list(set(x[1] for x in seq[:-1]))
            u_r.extend([u] * len(uniq))
            u_c.extend(uniq)
        R = sp.csr_matrix((np.ones(len(u_r), dtype=np.float32), (u_r, u_c)), shape=(n_users, num_items), dtype=np.float32)
        d_u = np.maximum(np.asarray(R.sum(axis=1)).ravel(), 1.0)
        d_i = np.maximum(np.asarray(R.sum(axis=0)).ravel(), 1.0)
        Rt = sp.diags(np.power(d_u, -pp).astype(np.float32)) @ R @ sp.diags(np.power(d_i, -pp).astype(np.float32))
        mr10, mn10, mr20, mn20 = np.zeros(n_users), np.zeros(n_users), np.zeros(n_users), np.zeros(n_users)
        ur10, un10, ur20, un20 = np.zeros(n_users), np.zeros(n_users), np.zeros(n_users), np.zeros(n_users)
        for u0 in range(0, n_users, batch_u):
            u1 = min(n_users, u0 + batch_u)
            Rb = R[u0:u1]
            z1 = ((Rb @ Rt.T) @ Rt).toarray()
            if sw > 0:
                z2 = ((sp.csr_matrix(z1) @ Rt.T) @ Rt).toarray()
                sub = (z1 + sw * (z1 - z2)).astype(np.float32)
            else:
                sub = z1.astype(np.float32)
            tgt = test_target[u0:u1, None]
            ur10[u0:u1], un10[u0:u1], ur20[u0:u1], un20[u0:u1] = score_metrics_from_matrix(sub, tgt, seen_sets[u0:u1], mask_seen=False)
            mr10[u0:u1], mn10[u0:u1], mr20[u0:u1], mn20[u0:u1] = score_metrics_from_matrix(sub, tgt, seen_sets[u0:u1], mask_seen=True)
        dt = time.time() - t0
        out[name] = {
            "masked": pack_summary(mr10, mn10, mr20, mn20, dt)[0],
            "unmasked": pack_summary(ur10, un10, ur20, un20, dt)[0],
        }

    # 4. EASE (reg=200 matching run_a2_tale_kernels_complete.py)
    ones = np.ones_like(feats["prof_dt_tr"], dtype=np.float32)
    Pe, te_t = invert_gram_fast(ones, feats, 200.0)
    m_res, _ = eval_cf_batched(Pe, te_t, ones, None, feats, d_mix=0.0, p_gam=0.0, mask_seen=True)
    u_res, _ = eval_cf_batched(Pe, te_t, ones, None, feats, d_mix=0.0, p_gam=0.0, mask_seen=False)
    del Pe
    gc.collect()
    out["EASE"] = {"masked": m_res, "unmasked": u_res}

    # 5. S-Walk (alpha=4.0, beta=4.0, gamma=0.5 matching run_a2_tale_kernels_complete.py)
    t0 = time.time()
    u_r, u_c, u_w, q_r, q_c, q_w, p_src, p_dst, p_w = [], [], [], [], [], [], [], [], []
    for u, seq in enumerate(sequences):
        tr = seq[:-1][-50:]
        m = len(tr)
        its = np.array([x[1] for x in tr], dtype=np.int32)
        pos_rev = np.arange(m - 1, -1, -1, dtype=np.float64)
        u_r.append(np.full(m, u, dtype=np.int32))
        u_c.append(its)
        u_w.append(np.ones(m, dtype=np.float32))
        q_r.append(np.full(m, u, dtype=np.int32))
        q_c.append(its)
        q_w.append(np.exp(-pos_rev / 4.0).astype(np.float32))
        for j in range(1, m):
            for k in range(max(0, j - 10), j):
                p_src.append(its[k])
                p_dst.append(its[j])
                p_w.append(math.exp(-(j - k) / 4.0))
    R = sp.csr_matrix((np.concatenate(u_w), (np.concatenate(u_r), np.concatenate(u_c))), shape=(n_users, num_items), dtype=np.float32)
    Q = sp.csr_matrix((np.concatenate(q_w), (np.concatenate(q_r), np.concatenate(q_c))), shape=(n_users, num_items), dtype=np.float32)
    d_u = np.maximum(np.asarray(R.sum(axis=1)).ravel(), 1.0)
    d_i = np.maximum(np.asarray(R.sum(axis=0)).ravel(), 1.0)
    R_u = sp.diags(np.power(d_u, -0.5).astype(np.float32)) @ R
    D_i_inv = sp.diags(np.power(d_i, -0.5).astype(np.float32))
    C = sp.csr_matrix((np.asarray(p_w, dtype=np.float32), (np.asarray(p_src, dtype=np.int32), np.asarray(p_dst, dtype=np.int32))), shape=(num_items, num_items), dtype=np.float32)
    d_out = np.maximum(np.asarray(C.sum(axis=1)).ravel(), 1.0)
    d_in = np.maximum(np.asarray(C.sum(axis=0)).ravel(), 1.0)
    P_dir = sp.diags(np.power(d_out, -0.5).astype(np.float32)) @ C @ sp.diags(np.power(d_in, -0.5).astype(np.float32))
    mr10, mn10, mr20, mn20 = np.zeros(n_users), np.zeros(n_users), np.zeros(n_users), np.zeros(n_users)
    ur10, un10, ur20, un20 = np.zeros(n_users), np.zeros(n_users), np.zeros(n_users), np.zeros(n_users)
    for u0 in range(0, n_users, batch_u):
        u1 = min(n_users, u0 + batch_u)
        Qb = Q[u0:u1]
        inter_s = (((Qb @ D_i_inv) @ R_u.T) @ R_u @ D_i_inv).toarray()
        intra_1 = (Qb @ P_dir).toarray()
        intra_2 = ((Qb @ P_dir) @ P_dir).toarray()
        sub = (0.5 * inter_s + 0.5 * (0.7 * intra_1 + 0.3 * intra_2)).astype(np.float32)
        tgt = test_target[u0:u1, None]
        ur10[u0:u1], un10[u0:u1], ur20[u0:u1], un20[u0:u1] = score_metrics_from_matrix(sub, tgt, seen_sets[u0:u1], mask_seen=False)
        mr10[u0:u1], mn10[u0:u1], mr20[u0:u1], mn20[u0:u1] = score_metrics_from_matrix(sub, tgt, seen_sets[u0:u1], mask_seen=True)
    dt = time.time() - t0
    out["S-Walk"] = {
        "masked": pack_summary(mr10, mn10, mr20, mn20, dt)[0],
        "unmasked": pack_summary(ur10, un10, ur20, un20, dt)[0],
    }

    # 6. SLIST (reg=200, tau_pos=4.0, alpha_mix=0.7 matching run_a2_tale_kernels_complete.py)
    t0 = time.time()
    u_r, u_c, u_w, src_r, src_c, src_w, tgt_r, tgt_c, tgt_w = [], [], [], [], [], [], [], [], []
    idx_cnt = 0
    for u, seq in enumerate(sequences):
        tr = seq[:-1][-50:]
        m = len(tr)
        its = np.array([x[1] for x in tr], dtype=np.int32)
        pos_rev = np.arange(m - 1, -1, -1, dtype=np.float64)
        u_r.append(np.full(m, u, dtype=np.int32))
        u_c.append(its)
        u_w.append(np.exp(-pos_rev / 4.0).astype(np.float32))
        start_j = max(0, m - 16)
        for j in range(start_j, m - 1):
            n_src = j + 1
            d_src = np.arange(j, -1, -1, dtype=np.float64)
            src_r.append(np.full(n_src, idx_cnt, dtype=np.int32))
            src_c.append(its[:n_src])
            src_w.append(np.exp(-d_src / 4.0).astype(np.float32))
            tgt_r.append(idx_cnt)
            tgt_c.append(its[j + 1])
            tgt_w.append(1.0)
            idx_cnt += 1
    X = sp.csr_matrix((np.concatenate(u_w), (np.concatenate(u_r), np.concatenate(u_c))), shape=(n_users, num_items), dtype=np.float32)
    S = sp.csr_matrix((np.concatenate(src_w), (np.concatenate(src_r), np.concatenate(src_c))), shape=(idx_cnt, num_items), dtype=np.float32)
    T = sp.csr_matrix((np.asarray(tgt_w, dtype=np.float32), (np.asarray(tgt_r, dtype=np.int32), np.asarray(tgt_c, dtype=np.int32))), shape=(idx_cnt, num_items), dtype=np.float32)
    G = (0.3 * (X.T @ X) + 0.7 * (S.T @ S)).toarray()
    G[np.arange(num_items), np.arange(num_items)] += np.float32(200.0)
    K_sp = (S.T @ T).tocsr()
    del S, T
    P = hybrid_gpu_chol_cpu_inv(G)
    del G
    diag_P = np.maximum(np.diag(P)[None, :], np.float32(1e-12)).astype(np.float32)
    mr10, mn10, mr20, mn20 = np.zeros(n_users), np.zeros(n_users), np.zeros(n_users), np.zeros(n_users)
    ur10, un10, ur20, un20 = np.zeros(n_users), np.zeros(n_users), np.zeros(n_users), np.zeros(n_users)
    for u0 in range(0, n_users, batch_u):
        u1 = min(n_users, u0 + batch_u)
        Xb = X[u0:u1]
        XP = (Xb @ P).astype(np.float32, copy=False)
        s_slis = Xb.toarray() - XP / diag_P
        s_slit = (K_sp.T.tocsr() @ XP.T).T.astype(np.float32, copy=False)
        sub = (0.3 * s_slis + 0.7 * s_slit).astype(np.float32)
        tgt = test_target[u0:u1, None]
        ur10[u0:u1], un10[u0:u1], ur20[u0:u1], un20[u0:u1] = score_metrics_from_matrix(sub, tgt, seen_sets[u0:u1], mask_seen=False)
        mr10[u0:u1], mn10[u0:u1], mr20[u0:u1], mn20[u0:u1] = score_metrics_from_matrix(sub, tgt, seen_sets[u0:u1], mask_seen=True)
    del P, K_sp
    gc.collect()
    dt = time.time() - t0
    out["SLIST"] = {
        "masked": pack_summary(mr10, mn10, mr20, mn20, dt)[0],
        "unmasked": pack_summary(ur10, un10, ur20, un20, dt)[0],
    }

    return out


def eval_personal_and_actr(sequences, num_items, d_actr=0.5, delta_days=1.0 / 86400.0):
    """
    Strictly leakage-free repeat-aware baselines (using ONLY historical timestamps <= t_{u, m_u}):
      - Personal-Freq: count descending, tie-broken by recency then global popularity
      - Personal-Recent: most recent interaction timestamp descending, tie-broken by count then global pop
      - ACT-R BLA: B(u, i) = ln sum_{j: i_j = i} (t_last - t_j + delta)^(-d)
                   (also returns sparse raw activation matrix A_ui = sum (dt + delta)^(-d) for hybrid)
    """
    n_users = len(sequences)
    pop_cnt = np.zeros(num_items, dtype=np.float64)
    for seq in sequences:
        for _, it in seq[:-1]:
            pop_cnt[it] += 1.0
    pop_top20 = np.argsort(-pop_cnt)[:25].tolist()

    def eval_ranking(get_ranked_fn):
        t0 = time.time()
        r10 = np.zeros(n_users, dtype=np.float64)
        n10 = np.zeros(n_users, dtype=np.float64)
        r20 = np.zeros(n_users, dtype=np.float64)
        n20 = np.zeros(n_users, dtype=np.float64)
        for u, seq in enumerate(sequences):
            tgt = seq[-1][1]
            top = get_ranked_fn(seq[:-1])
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
        cnt = {}
        last_t = {}
        for ts, it in tr:
            cnt[it] = cnt.get(it, 0) + 1
            last_t[it] = ts
        items = sorted(cnt.keys(), key=lambda it: (cnt[it], last_t[it], pop_cnt[it]), reverse=True)
        return items[:20]

    def rank_recent(tr):
        cnt = {}
        last_t = {}
        for ts, it in tr:
            cnt[it] = cnt.get(it, 0) + 1
            last_t[it] = ts
        items = sorted(last_t.keys(), key=lambda it: (last_t[it], cnt[it], pop_cnt[it]), reverse=True)
        return items[:20]

    def rank_actr(tr):
        t_last = tr[-1][0] / 86400.0
        act = {}
        for ts, it in tr:
            dt = max(0.0, t_last - ts / 86400.0) + delta_days
            act[it] = act.get(it, 0.0) + (dt ** (-d_actr))
        # ln(act) is strictly monotone in act
        items = sorted(act.keys(), key=lambda it: (act[it], pop_cnt[it]), reverse=True)
        return items[:20]

    pf_res, pf_uv = eval_ranking(rank_freq)
    pr_res, pr_uv = eval_ranking(rank_recent)
    ac_res, ac_uv = eval_ranking(rank_actr)
    return (pf_res, pf_uv), (pr_res, pr_uv), (ac_res, ac_uv)


def build_actr_log1p_sparse(sequences, num_items, d_actr, delta_days=1.0 / 86400.0):
    """Build sparse matrix M[u, i] = ln(1 + sum_{j: i_j=i} (t_last - t_j + delta)^(-d))."""
    rows, cols, vals = [], [], []
    for u, seq in enumerate(sequences):
        tr = seq[:-1]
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


def fit_tale_components(sequences, num_items, reg, tau_train, kernel_name, k_param, beta, tau_inf, trend_counts, inf_mode="Train-Only", tau_inf_real=None, alpha_inf_real=None):
    """Fit TALE and return (P_or_Pg, K_sp, X_inf, test_target, seen_sets, fit_time)."""
    t0 = time.time()
    n_users = len(sequences)
    pre = preextract_tale_pairs(sequences, 50, trend_counts)
    w_src = eval_temporal_kernel(pre["src_dt"], tau_train, kernel_name, k_param)
    if abs(beta) > 1e-12:
        w_src = w_src * np.power(pre["src_cnt"], beta)
        w_tgt = np.power(pre["tgt_cnt"], beta)
    else:
        w_tgt = np.ones_like(pre["tgt_cnt"])
    S = sp.csr_matrix((w_src.astype(np.float32), (pre["src_rows"], pre["src_cols"])), shape=(pre["idx_count"], num_items), dtype=np.float32)
    T = sp.csr_matrix((w_tgt.astype(np.float32), (pre["tgt_rows"], pre["tgt_cols"])), shape=(pre["idx_count"], num_items), dtype=np.float32)
    G = (S.T @ S).toarray()
    G[np.arange(num_items), np.arange(num_items)] += np.float32(reg)
    K_sp = (S.T @ T).tocsr()
    del S, T
    P = hybrid_gpu_chol_cpu_inv(G) if num_items > 13000 else None
    if P is None:
        G_t = torch.from_numpy(G).to(device="cuda", dtype=torch.float32)
        del G
        L_t = torch.linalg.cholesky(G_t)
        del G_t
        P = torch.cholesky_inverse(L_t).cpu().numpy()
        del L_t
        torch.cuda.empty_cache()
    else:
        del G

    inf_u, inf_i, inf_w = [], [], []
    test_target = np.zeros(n_users, dtype=np.int32)
    seen_sets = []
    for u, seq in enumerate(sequences):
        tr = seq[:-1]
        test_target[u] = seq[-1][1]
        seen_sets.append(set(x[1] for x in tr))
        tr_w = tr[-50:]
        m = len(tr_w)
        if inf_mode == "Train-Only":
            pos = np.arange(m - 1, -1, -1, dtype=np.float64)
            w = np.exp(-pos / max(tau_inf, 1e-9))
        else:
            ts = np.array([x[0] for x in tr_w], dtype=np.float64) / 86400.0
            dt_q = np.maximum(0.0, ts[-1] - ts)
            w = eval_temporal_kernel(dt_q, tau_inf_real, kernel_name, alpha_inf_real)
        inf_u.append(np.full(m, u, dtype=np.int32))
        inf_i.append(np.array([x[1] for x in tr_w], dtype=np.int32))
        inf_w.append(w.astype(np.float32))
    X_inf = sp.csr_matrix(
        (np.concatenate(inf_w), (np.concatenate(inf_u), np.concatenate(inf_i))),
        shape=(n_users, num_items),
        dtype=np.float32,
    )
    return P, K_sp, X_inf, test_target, seen_sets, time.time() - t0


def eval_tale_actr_hybrid(P, K_sp, X_inf, A_log_sp, test_target, seen_sets, weights, batch_u=1500):
    """
    Evaluate TALE + ACT-R BLA linear hybrid for a list of blend weights w in [0, 1]:
      score(u, i) = (1 - w) * zscore_u(s_TALE(u, i)) + w * zscore_u(ln(1 + A_ACTR(u, i)))
    Simultaneously evaluates all weights in ONE batched pass!
    """
    n_users, num_items = X_inf.shape
    res_map = {w: [np.zeros(n_users), np.zeros(n_users), np.zeros(n_users), np.zeros(n_users)] for w in weights}
    KT = K_sp.T.tocsr()
    use_gpu = torch.cuda.is_available()
    KT_g = _csr_to_torch_gpu(KT) if use_gpu else None
    P_g = torch.from_numpy(P).to("cuda", dtype=torch.float32) if (use_gpu and num_items <= 13000) else None

    for u0 in range(0, n_users, batch_u):
        u1 = min(n_users, u0 + batch_u)
        if use_gpu:
            if P_g is not None:
                Xb_g = _csr_to_torch_gpu(X_inf[u0:u1])
                XP_g = torch.sparse.mm(Xb_g, P_g)
                del Xb_g
            else:
                XP_g = torch.from_numpy((X_inf[u0:u1] @ P).astype(np.float32, copy=False)).to("cuda")
            s_tale = torch.sparse.mm(KT_g, XP_g.T).T.cpu().numpy()
            del XP_g
        else:
            s_tale = (KT @ (X_inf[u0:u1] @ P).T).T.astype(np.float32, copy=False)

        s_actr = A_log_sp[u0:u1].toarray().astype(np.float32, copy=False)
        # Per-user z-score normalization
        mu_t = s_tale.mean(axis=1, keepdims=True)
        sd_t = np.maximum(s_tale.std(axis=1, keepdims=True), 1e-8)
        z_tale = (s_tale - mu_t) / sd_t

        mu_a = s_actr.mean(axis=1, keepdims=True)
        sd_a = np.maximum(s_actr.std(axis=1, keepdims=True), 1e-8)
        z_actr = (s_actr - mu_a) / sd_a

        tgt = test_target[u0:u1, None]
        for w in weights:
            sub = ((1.0 - w) * z_tale + w * z_actr).astype(np.float32)
            r10, n10, r20, n20 = score_metrics_from_matrix(sub, tgt, seen_sets[u0:u1], mask_seen=False)
            res_map[w][0][u0:u1] = r10
            res_map[w][1][u0:u1] = n10
            res_map[w][2][u0:u1] = r20
            res_map[w][3][u0:u1] = n20

    del P_g, KT_g
    if use_gpu:
        torch.cuda.empty_cache()

    out = {}
    for w in weights:
        out[w] = pack_summary(*res_map[w], 0.0)
    return out


def main():
    ra_8k = json.load(open(os.path.join(P0_RES_DIR, "route_a_tale_8kernels_results.json"), encoding="utf-8"))
    v3_p1 = json.load(open(os.path.join(P0_RES_DIR, "v3_part1_results.json"), encoding="utf-8"))
    out_path = os.path.join(P0_RES_DIR, "v3_part2_p03_results.json")
    all_out = {}

    d_grid = [0.1, 0.3, 0.5, 0.7, 0.9, 1.2]
    w_grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    for ds_name in ["Foursquare-TKY", "Gowalla"]:
        print("\n" + "=" * 78)
        print(f"P0-3 REPEAT-AWARE & UNMASKED CLOSED-FORM BASELINES: {ds_name}")
        print("=" * 78, flush=True)
        seqs, n_u, n_i = load_dataset(ds_name)
        val_seqs = build_val_sequences(seqs)

        # 1. All closed-form baselines (Masked + Unmasked)
        cf_both = eval_closed_form_both_modes(seqs, n_i)
        print("  [Closed-Form Baselines (Masked / Unmasked NDCG@10)]:")
        for m, r in cf_both.items():
            print(f"    {m:14s} | M: R@10={r['masked']['Recall@10']:5.2f} N@10={r['masked']['NDCG@10']:5.2f} | U: R@10={r['unmasked']['Recall@10']:5.2f} N@10={r['unmasked']['NDCG@10']:5.2f}", flush=True)

        # 2. Tune ACT-R BLA d on validation (Unmasked)
        best_d, best_v_ac = 0.5, -1.0
        val_d_curve = {}
        for d_val in d_grid:
            _, _, (ac_v, _) = eval_personal_and_actr(val_seqs, n_i, d_actr=d_val)
            val_d_curve[str(d_val)] = ac_v["NDCG@10"]
            if ac_v["NDCG@10"] > best_v_ac:
                best_v_ac, best_d = ac_v["NDCG@10"], d_val
        print(f"  [ACT-R BLA Val sweep]: {val_d_curve} -> best_d={best_d}", flush=True)

        (pf_res, pf_uv), (pr_res, pr_uv), (ac_res, ac_uv) = eval_personal_and_actr(seqs, n_i, d_actr=best_d)
        ac_res["best_d"] = best_d
        print(f"  Personal-Freq  | U: R@10={pf_res['Recall@10']:5.2f} N@10={pf_res['NDCG@10']:5.2f} R@20={pf_res['Recall@20']:5.2f}", flush=True)
        print(f"  Personal-Rec   | U: R@10={pr_res['Recall@10']:5.2f} N@10={pr_res['NDCG@10']:5.2f} R@20={pr_res['Recall@20']:5.2f}", flush=True)
        print(f"  ACT-R BLA      | U: R@10={ac_res['Recall@10']:5.2f} N@10={ac_res['NDCG@10']:5.2f} R@20={ac_res['Recall@20']:5.2f} (d={best_d})", flush=True)

        # 3. TALE + ACT-R BLA Hybrid (both Train-Only and Both regimes!)
        base_cfg = ra_8k[ds_name]["base_tale_cfg"]
        reg, beta, tau_inf, win_days = base_cfg["reg_weight"], base_cfg["beta"], base_cfg["tau_inf"], base_cfg["window_days"]
        ml_cfg_u = ra_8k[ds_name]["unmasked_results"]["ML_Exact"]["best_cfg"]
        both_ml_cfg = v3_p1["p01_train_vs_inf"][ds_name]["modes"]["unmasked"]["summary"]["Both"]["ML_Exact"]["cfg"]

        tc_val = compute_causal_trend_counts(val_seqs, window_days=win_days)
        tc_te = compute_causal_trend_counts(seqs, window_days=win_days)
        A_val = build_actr_log1p_sparse(val_seqs, n_i, d_actr=best_d)
        A_te = build_actr_log1p_sparse(seqs, n_i, d_actr=best_d)

        hybrids = {}
        tale_uvs = {}
        for regime_tag, inf_m, t_tr, a_tr, t_inf_r, a_inf_r in [
            ("TALE_ML_TrainOnly", "Train-Only", ml_cfg_u["tau_train"], ml_cfg_u["param"], None, None),
            ("TALE_ML_Both", "Both", both_ml_cfg["tau_train"], both_ml_cfg["param"], both_ml_cfg["tau_q"], both_ml_cfg["param"]),
        ]:
            Pv, Kv, Xv, tgt_v, seen_v, _ = fit_tale_components(
                val_seqs, n_i, reg, t_tr, "ML_Exact", a_tr, beta, tau_inf, tc_val,
                inf_mode=inf_m, tau_inf_real=t_inf_r, alpha_inf_real=a_inf_r,
            )
            val_hyb = eval_tale_actr_hybrid(Pv, Kv, Xv, A_val, tgt_v, seen_v, w_grid)
            del Pv, Kv, Xv
            gc.collect()
            best_w = max(w_grid, key=lambda w: val_hyb[w][0]["NDCG@10"])

            Pt, Kt, Xt, tgt_t, seen_t, ft = fit_tale_components(
                seqs, n_i, reg, t_tr, "ML_Exact", a_tr, beta, tau_inf, tc_te,
                inf_mode=inf_m, tau_inf_real=t_inf_r, alpha_inf_real=a_inf_r,
            )
            te_hyb = eval_tale_actr_hybrid(Pt, Kt, Xt, A_te, tgt_t, seen_t, [0.0, best_w])
            del Pt, Kt, Xt
            gc.collect()

            pure_res, pure_uv = te_hyb[0.0]
            hyb_res, hyb_uv = te_hyb[best_w]
            hyb_res["best_w_actr"] = best_w
            hyb_res["best_d_actr"] = best_d
            hyb_res["val_curve"] = {str(w): val_hyb[w][0]["NDCG@10"] for w in w_grid}
            hyb_res["time_sec"] = round(ft, 3)

            tale_uvs[regime_tag] = pure_uv
            tale_uvs[f"{regime_tag}+ACTR"] = hyb_uv
            hybrids[f"{regime_tag}_pure"] = pure_res
            hybrids[f"{regime_tag}+ACTR"] = hyb_res
            print(f"  {regime_tag:18s} | Pure N@10={pure_res['NDCG@10']:5.2f} (R@10={pure_res['Recall@10']:5.2f}) | +ACT-R (w={best_w:.1f}) N@10={hyb_res['NDCG@10']:5.2f} (R@10={hyb_res['Recall@10']:5.2f}, R@20={hyb_res['Recall@20']:5.2f})", flush=True)

        # 4. Paired statistical tests (Wilcoxon + 95% CI)
        stats = {}
        rivals = {"Personal-Freq": pf_uv, "Personal-Recent": pr_uv, "ACT-R_BLA": ac_uv}
        for model_tag in ["TALE_ML_TrainOnly", "TALE_ML_TrainOnly+ACTR", "TALE_ML_Both", "TALE_ML_Both+ACTR"]:
            stats[model_tag] = {}
            p_raw = {}
            for rname, ruv in rivals.items():
                st = paired_stat_test(tale_uvs[model_tag]["NDCG@10"], ruv["NDCG@10"])
                stats[model_tag][f"vs_{rname}"] = st
                p_raw[f"vs_{rname}"] = st["p_wilcoxon"]
            if "+ACTR" in model_tag:
                base_tag = model_tag.replace("+ACTR", "")
                st = paired_stat_test(tale_uvs[model_tag]["NDCG@10"], tale_uvs[base_tag]["NDCG@10"])
                stats[model_tag][f"vs_{base_tag}"] = st
                p_raw[f"vs_{base_tag}"] = st["p_wilcoxon"]
            ph = holm_correction(p_raw)
            for k in stats[model_tag]:
                stats[model_tag][k]["p_holm"] = ph[k]

        all_out[ds_name] = {
            "closed_form_both_modes": cf_both,
            "repeat_baselines": {
                "Personal-Freq": pf_res,
                "Personal-Recent": pr_res,
                "ACT-R_BLA": ac_res,
                "ACT-R_val_d_curve": val_d_curve,
            },
            "hybrids": hybrids,
            "stats": stats,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_out, f, indent=2, ensure_ascii=False)
        print(f"  >>> Saved {ds_name} to {out_path}", flush=True)


if __name__ == "__main__":
    main()
