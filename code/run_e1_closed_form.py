import os
import gc
import time
import json
import math
import numpy as np
import scipy.sparse as sp
from scipy.linalg import lapack
import torch

from core import (
    P0_RES_DIR,
    DATASET_PATHS,
    FINE_TS_DATASETS,
    load_dataset,
    build_val_sequences,
    build_cf_features,
    invert_gram_fast,
    eval_cf_batched,
    evaluate_score_matrix,
    paired_stat_test,
    _csr_to_torch_gpu,
)


def compute_causal_trend_counts(sequences, window_days):
    """
    Causal trend-aware popularity counts matching official TALE (psm1206/TALE):
    For each training interaction (u, k) of item i at time t, counts how many
    training interactions of item i occurred in [t - window_days, t].
    Uses ONLY training prefix seq[:-1] to prevent any test/val leakage.
    """
    # Collect all training timestamps per item
    item_times = {}
    for seq in sequences:
        for t_sec, it in seq[:-1]:
            item_times.setdefault(it, []).append(t_sec / 86400.0)
    for it in item_times:
        item_times[it] = np.sort(np.asarray(item_times[it], dtype=np.float64))

    user_counts = []
    for seq in sequences:
        c_list = np.ones(len(seq) - 1, dtype=np.float64)
        for idx, (t_sec, it) in enumerate(seq[:-1]):
            t_d = t_sec / 86400.0
            arr = item_times[it]
            right = np.searchsorted(arr, t_d, side="right")
            left = np.searchsorted(arr, t_d - window_days, side="left")
            c_list[idx] = max(1.0, float(right - left))
        user_counts.append(c_list)
    return user_counts


def run_tale_official(sequences, num_items, max_seq_len, reg_weight, tau_train, c_floor, beta, tau_inf, trend_counts, batch_u=4000):
    """
    Faithful implementation of official TALE (WSDM'25, github.com/psm1206/TALE):
      1. Single-target augmentation over all training sub-prefixes
      2. Clipped exponential time-interval weighting: max(exp(-dt / tau_train), c_floor)
      3. Trend-aware normalization: count^beta on both source and target
      4. Closed-form solve: B = (S^T S + reg_weight * I)^{-1} (S^T T)
      5. Leakage-free inference: X_inf with positional decay exp(-pos / tau_inf)
    Computed associatively as (X_inf @ P) @ K where P = (S^T S + reg*I)^{-1} and K = S^T T
    to avoid materializing dense |I|x|I| B unnecessarily and stay fast on GPU/CPU.
    """
    t0 = time.time()
    n_users = len(sequences)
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

    src_rows = np.concatenate(src_rows)
    src_cols = np.concatenate(src_cols)
    src_dt = np.concatenate(src_dt)
    src_cnt = np.concatenate(src_cnt)
    tgt_rows = np.asarray(tgt_rows, dtype=np.int32)
    tgt_cols = np.asarray(tgt_cols, dtype=np.int32)
    tgt_cnt = np.asarray(tgt_cnt, dtype=np.float64)

    w_src = np.maximum(np.exp(-src_dt / max(tau_train, 1e-9)), c_floor)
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

    if torch.cuda.is_available() and num_items <= 13000:
        G_t = torch.from_numpy(G).to(device="cuda", dtype=torch.float32)
        del G
        L_t = torch.linalg.cholesky(G_t)
        del G_t
        P_t = torch.cholesky_inverse(L_t)
        del L_t
        P = P_t.cpu().numpy()
        del P_t
        torch.cuda.empty_cache()
    else:
        c_f, _ = lapack.spotrf(G, lower=False, clean=False, overwrite_a=True)
        P, _ = lapack.spotri(c_f, lower=False, overwrite_c=True)
        i_lo = np.tril_indices(num_items, -1)
        P[i_lo] = P.T[i_lo]

    # Evaluate one or multiple tau_inf values sharing the same P and K_sp!
    tau_list = tau_inf if isinstance(tau_inf, (list, tuple)) else [tau_inf]
    use_gpu = torch.cuda.is_available()
    use_gpu_P = use_gpu and (num_items <= 13000)
    P_g = torch.from_numpy(P).to("cuda", dtype=torch.float32) if use_gpu_P else None
    KT_g = _csr_to_torch_gpu(K_sp.T) if use_gpu else None

    results_by_tau = {}
    for t_inf in tau_list:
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
            w = np.exp(-pos / max(t_inf, 1e-9))
            inf_u.append(np.full(m, u, dtype=np.int32))
            inf_i.append(np.array([x[1] for x in tr], dtype=np.int32))
            inf_w.append(w.astype(np.float32))

        X_inf = sp.csr_matrix(
            (np.concatenate(inf_w), (np.concatenate(inf_u), np.concatenate(inf_i))),
            shape=(n_users, num_items),
            dtype=np.float32,
        )

        rec10_u = np.zeros(n_users, dtype=np.float64)
        ndcg10_u = np.zeros(n_users, dtype=np.float64)
        rec20_u = np.zeros(n_users, dtype=np.float64)
        ndcg20_u = np.zeros(n_users, dtype=np.float64)

        b_u = min(batch_u, 2000 if num_items > 13000 else 3000)
        for u0 in range(0, n_users, b_u):
            u1 = min(n_users, u0 + b_u)
            if use_gpu:
                if use_gpu_P:
                    Xb_g = _csr_to_torch_gpu(X_inf[u0:u1])
                    XP_g = torch.sparse.mm(Xb_g, P_g)
                    del Xb_g
                else:
                    XP_g = torch.from_numpy((X_inf[u0:u1] @ P).astype(np.float32, copy=False)).to("cuda")
                sub_g = torch.sparse.mm(KT_g, XP_g.T).T.contiguous()
                del XP_g
                m_rows, m_cols = [], []
                for u in range(u0, u1):
                    ss = seen_sets[u]
                    if ss:
                        m_rows.extend([u - u0] * len(ss))
                        m_cols.extend(ss)
                if m_rows:
                    sub_g[torch.tensor(m_rows, device="cuda", dtype=torch.long), torch.tensor(m_cols, device="cuda", dtype=torch.long)] = -1e9
                _, topk_g = torch.topk(sub_g, 20, dim=1)
                sorted_top = topk_g.cpu().numpy()
                del sub_g, topk_g
            else:
                sub_s = (X_inf[u0:u1] @ P) @ K_sp
                if sp.issparse(sub_s):
                    sub_s = sub_s.toarray()
                sub_s = np.asarray(sub_s, dtype=np.float32)
                for u in range(u0, u1):
                    sub_s[u - u0, list(seen_sets[u])] = -1e9
                top_idx = np.argpartition(-sub_s, 20, axis=1)[:, :20]
                r_idx = np.arange(u1 - u0)[:, None]
                ord_idx = np.argsort(-sub_s[r_idx, top_idx], axis=1)
                sorted_top = top_idx[r_idx, ord_idx]

            tgt_sub = test_target[u0:u1, None]
            hits10 = sorted_top[:, :10] == tgt_sub
            rec10_u[u0:u1] = np.any(hits10, axis=1).astype(np.float64) * 100.0
            r10 = np.where(hits10)
            ndcg10_u[u0 + r10[0]] = (1.0 / np.log2(r10[1] + 2.0)) * 100.0

            hits20 = sorted_top[:, :20] == tgt_sub
            rec20_u[u0:u1] = np.any(hits20, axis=1).astype(np.float64) * 100.0
            r20 = np.where(hits20)
            ndcg20_u[u0 + r20[0]] = (1.0 / np.log2(r20[1] + 2.0)) * 100.0

        tot_t = time.time() - t0
        u_vecs = {"Recall@10": rec10_u, "NDCG@10": ndcg10_u, "Recall@20": rec20_u, "NDCG@20": ndcg20_u}
        summary = {
            "time_sec": round(tot_t, 3),
            "Recall@10": round(float(np.mean(rec10_u)), 4),
            "NDCG@10": round(float(np.mean(ndcg10_u)), 4),
            "Recall@20": round(float(np.mean(rec20_u)), 4),
            "NDCG@20": round(float(np.mean(ndcg20_u)), 4),
        }
        results_by_tau[t_inf] = (summary, u_vecs)

    del P, K_sp, P_g, KT_g
    if use_gpu:
        torch.cuda.empty_cache()
    gc.collect()
    if isinstance(tau_inf, (list, tuple)):
        return results_by_tau
    return results_by_tau[tau_inf]


def run_slist_official(sequences, num_items, reg_weight, tau_pos, alpha_mix, max_seq_len=50, batch_u=4000):
    """
    Faithful SLIST (WWW'21): combines SLIS (zero-diag autoencoder on position-weighted matrix)
    and SLIT (partial-session directed transition regression S -> T).
    """
    t0 = time.time()
    n_users = len(sequences)
    # Build SLIS full-sequence matrix (with mild recency weight) and SLIT source->target matrices
    u_rows, u_cols, u_vals = [], [], []
    src_r, src_c, src_w = [], [], []
    tgt_r, tgt_c, tgt_w = [], [], []
    test_target = np.zeros(n_users, dtype=np.int32)
    seen_sets = []
    idx_cnt = 0

    for u, seq in enumerate(sequences):
        tr = seq[:-1]
        test_target[u] = seq[-1][1]
        seen_sets.append(set(x[1] for x in tr))
        if len(tr) > max_seq_len:
            tr = tr[-max_seq_len:]
        m = len(tr)
        its = np.array([x[1] for x in tr], dtype=np.int32)
        pos_rev = np.arange(m - 1, -1, -1, dtype=np.float64)
        w_u = np.exp(-pos_rev / max(tau_pos, 1e-6))
        u_rows.append(np.full(m, u, dtype=np.int32))
        u_cols.append(its)
        u_vals.append(w_u.astype(np.float32))

        # SLIT partial sessions (last up to 15 targets per user for scalability)
        start_j = max(0, m - 16)
        for j in range(start_j, m - 1):
            n_src = j + 1
            d_src = np.arange(j, -1, -1, dtype=np.float64)
            src_r.append(np.full(n_src, idx_cnt, dtype=np.int32))
            src_c.append(its[:n_src])
            src_w.append(np.exp(-d_src / max(tau_pos, 1e-6)).astype(np.float32))
            tgt_r.append(idx_cnt)
            tgt_c.append(its[j + 1])
            tgt_w.append(1.0)
            idx_cnt += 1

    X = sp.csr_matrix(
        (np.concatenate(u_vals), (np.concatenate(u_rows), np.concatenate(u_cols))),
        shape=(n_users, num_items),
        dtype=np.float32,
    )
    S = sp.csr_matrix(
        (np.concatenate(src_w), (np.concatenate(src_r), np.concatenate(src_c))),
        shape=(idx_cnt, num_items),
        dtype=np.float32,
    )
    T = sp.csr_matrix(
        (np.asarray(tgt_w, dtype=np.float32), (np.asarray(tgt_r, dtype=np.int32), np.asarray(tgt_c, dtype=np.int32))),
        shape=(idx_cnt, num_items),
        dtype=np.float32,
    )

    # Combined Gram: (1-a) X^T X + a S^T S + reg I, RHS: (1-a) X^T X + a S^T T (SLIST joint closed form)
    # Solve SLIS and SLIT cleanly using joint Gram or two solves
    G = ((1.0 - alpha_mix) * (X.T @ X) + alpha_mix * (S.T @ S)).toarray()
    G[np.arange(num_items), np.arange(num_items)] += np.float32(reg_weight)
    K_sp = (S.T @ T).tocsr()
    del S, T

    if torch.cuda.is_available() and num_items <= 13000:
        G_t = torch.from_numpy(G).to(device="cuda", dtype=torch.float32)
        del G
        L_t = torch.linalg.cholesky(G_t)
        del G_t
        P_t = torch.cholesky_inverse(L_t)
        del L_t
        P = P_t.cpu().numpy()
        del P_t
        torch.cuda.empty_cache()
    else:
        c_f, _ = lapack.spotrf(G, lower=False, clean=False, overwrite_a=True)
        P, _ = lapack.spotri(c_f, lower=False, overwrite_c=True)
        i_lo = np.tril_indices(num_items, -1)
        P[i_lo] = P.T[i_lo]

    diag_P_np = np.maximum(np.diag(P)[None, :], np.float32(1e-12)).astype(np.float32)
    rec10_u = np.zeros(n_users, dtype=np.float64)
    ndcg10_u = np.zeros(n_users, dtype=np.float64)
    rec20_u = np.zeros(n_users, dtype=np.float64)
    ndcg20_u = np.zeros(n_users, dtype=np.float64)

    use_gpu = torch.cuda.is_available()
    use_gpu_P = use_gpu and (num_items <= 13000)
    P_g = torch.from_numpy(P).to("cuda", dtype=torch.float32) if use_gpu_P else None
    diag_P_g = torch.from_numpy(diag_P_np).to("cuda", dtype=torch.float32) if use_gpu else None
    KT_g = _csr_to_torch_gpu(K_sp.T) if use_gpu else None
    b_u = min(batch_u, 2000 if num_items > 13000 else 3000)

    for u0 in range(0, n_users, b_u):
        u1 = min(n_users, u0 + b_u)
        X_b = X[u0:u1]
        if use_gpu:
            if use_gpu_P:
                Xb_g = _csr_to_torch_gpu(X_b)
                XP_g = torch.sparse.mm(Xb_g, P_g)
                del Xb_g
            else:
                XP_g = torch.from_numpy((X_b @ P).astype(np.float32, copy=False)).to("cuda")
            s_slis_g = torch.from_numpy(X_b.toarray()).to("cuda", dtype=torch.float32) - XP_g / diag_P_g
            s_slit_g = torch.sparse.mm(KT_g, XP_g.T).T.contiguous()
            sub_g = (1.0 - alpha_mix) * s_slis_g + alpha_mix * s_slit_g
            del XP_g, s_slis_g, s_slit_g
            m_rows, m_cols = [], []
            for u in range(u0, u1):
                ss = seen_sets[u]
                if ss:
                    m_rows.extend([u - u0] * len(ss))
                    m_cols.extend(ss)
            if m_rows:
                sub_g[torch.tensor(m_rows, device="cuda", dtype=torch.long), torch.tensor(m_cols, device="cuda", dtype=torch.long)] = -1e9
            _, topk_g = torch.topk(sub_g, 20, dim=1)
            sorted_top = topk_g.cpu().numpy()
            del sub_g, topk_g
        else:
            XP = (X_b @ P).astype(np.float32, copy=False)
            s_slis = X_b.toarray() - XP / diag_P_np
            s_slit = (K_sp.T.tocsr() @ XP.T).T.astype(np.float32, copy=False)
            sub_s = (np.float32(1.0 - alpha_mix) * s_slis + np.float32(alpha_mix) * s_slit)
            for u in range(u0, u1):
                sub_s[u - u0, list(seen_sets[u])] = -1e9
            top_idx = np.argpartition(-sub_s, 20, axis=1)[:, :20]
            r_idx = np.arange(u1 - u0)[:, None]
            ord_idx = np.argsort(-sub_s[r_idx, top_idx], axis=1)
            sorted_top = top_idx[r_idx, ord_idx]
        tgt_sub = test_target[u0:u1, None]

        hits10 = sorted_top[:, :10] == tgt_sub
        rec10_u[u0:u1] = np.any(hits10, axis=1).astype(np.float64) * 100.0
        r10 = np.where(hits10)
        ndcg10_u[u0 + r10[0]] = (1.0 / np.log2(r10[1] + 2.0)) * 100.0

        hits20 = sorted_top[:, :20] == tgt_sub
        rec20_u[u0:u1] = np.any(hits20, axis=1).astype(np.float64) * 100.0
        r20 = np.where(hits20)
        ndcg20_u[u0 + r20[0]] = (1.0 / np.log2(r20[1] + 2.0)) * 100.0

    del P, K_sp, P_g, diag_P_g, KT_g
    if use_gpu:
        torch.cuda.empty_cache()
    gc.collect()
    tot_t = time.time() - t0
    u_vecs = {"Recall@10": rec10_u, "NDCG@10": ndcg10_u, "Recall@20": rec20_u, "NDCG@20": ndcg20_u}
    summary = {
        "time_sec": round(tot_t, 3),
        "Recall@10": round(float(np.mean(rec10_u)), 4),
        "NDCG@10": round(float(np.mean(ndcg10_u)), 4),
        "Recall@20": round(float(np.mean(rec20_u)), 4),
        "NDCG@20": round(float(np.mean(ndcg20_u)), 4),
    }
    return summary, u_vecs


def run_swalk(sequences, num_items, alpha_decay, beta_step, gamma_mix, max_seq_len=50, batch_u=4000):
    """
    S-Walk (WSDM'22): Closed-form inter- & intra-session random walk.
    Combines session-item bipartite 2-step random walk (inter-session) and
    directed transition matrix random walk (intra-session) with exponential query decay.
    """
    t0 = time.time()
    n_users = len(sequences)
    u_r, u_c, u_w = [], [], []
    q_r, q_c, q_w = [], [], []
    p_src, p_dst, p_w = [], [], []
    test_target = np.zeros(n_users, dtype=np.int32)
    seen_sets = []

    for u, seq in enumerate(sequences):
        tr = seq[:-1]
        test_target[u] = seq[-1][1]
        seen_sets.append(set(x[1] for x in tr))
        if len(tr) > max_seq_len:
            tr = tr[-max_seq_len:]
        m = len(tr)
        its = np.array([x[1] for x in tr], dtype=np.int32)
        pos_rev = np.arange(m - 1, -1, -1, dtype=np.float64)
        u_r.append(np.full(m, u, dtype=np.int32))
        u_c.append(its)
        u_w.append(np.ones(m, dtype=np.float32))
        q_r.append(np.full(m, u, dtype=np.int32))
        q_c.append(its)
        q_w.append(np.exp(-pos_rev / max(alpha_decay, 1e-6)).astype(np.float32))

        for j in range(1, m):
            for k in range(max(0, j - 10), j):
                p_src.append(its[k])
                p_dst.append(its[j])
                p_w.append(math.exp(-(j - k) / max(beta_step, 1e-6)))

    R = sp.csr_matrix((np.concatenate(u_w), (np.concatenate(u_r), np.concatenate(u_c))), shape=(n_users, num_items), dtype=np.float32)
    Q = sp.csr_matrix((np.concatenate(q_w), (np.concatenate(q_r), np.concatenate(q_c))), shape=(n_users, num_items), dtype=np.float32)
    # Inter-session transition: D_i^{-1} R^T D_u^{-1} R
    d_u = np.maximum(np.asarray(R.sum(axis=1)).ravel(), 1.0)
    d_i = np.maximum(np.asarray(R.sum(axis=0)).ravel(), 1.0)
    R_u = sp.diags(np.power(d_u, -0.5).astype(np.float32)) @ R
    D_i_inv = sp.diags(np.power(d_i, -0.5).astype(np.float32))

    # Intra-session directed random walk: D_out^{-1} C
    C = sp.csr_matrix((np.asarray(p_w, dtype=np.float32), (np.asarray(p_src, dtype=np.int32), np.asarray(p_dst, dtype=np.int32))), shape=(num_items, num_items), dtype=np.float32)
    d_out = np.maximum(np.asarray(C.sum(axis=1)).ravel(), 1.0)
    d_in = np.maximum(np.asarray(C.sum(axis=0)).ravel(), 1.0)
    P_dir = sp.diags(np.power(d_out, -0.5).astype(np.float32)) @ C @ sp.diags(np.power(d_in, -0.5).astype(np.float32))

    rec10_u = np.zeros(n_users, dtype=np.float64)
    ndcg10_u = np.zeros(n_users, dtype=np.float64)
    rec20_u = np.zeros(n_users, dtype=np.float64)
    ndcg20_u = np.zeros(n_users, dtype=np.float64)

    for u0 in range(0, n_users, batch_u):
        u1 = min(n_users, u0 + batch_u)
        Qb = Q[u0:u1]
        # Associative inter-session 2-step walk: ((Qb D_i^{-0.5}) R_u^T) R_u D_i^{-0.5}
        inter_s = (((Qb @ D_i_inv) @ R_u.T) @ R_u @ D_i_inv).toarray()
        intra_1 = (Qb @ P_dir).toarray()
        intra_2 = ((Qb @ P_dir) @ P_dir).toarray()
        sub_s = ((1.0 - gamma_mix) * inter_s + gamma_mix * (0.7 * intra_1 + 0.3 * intra_2)).astype(np.float32)
        for u in range(u0, u1):
            sub_s[u - u0, list(seen_sets[u])] = -1e9
        top_idx = np.argpartition(-sub_s, 20, axis=1)[:, :20]
        r_idx = np.arange(u1 - u0)[:, None]
        ord_idx = np.argsort(-sub_s[r_idx, top_idx], axis=1)
        sorted_top = top_idx[r_idx, ord_idx]
        tgt_sub = test_target[u0:u1, None]

        hits10 = sorted_top[:, :10] == tgt_sub
        rec10_u[u0:u1] = np.any(hits10, axis=1).astype(np.float64) * 100.0
        r10 = np.where(hits10)
        ndcg10_u[u0 + r10[0]] = (1.0 / np.log2(r10[1] + 2.0)) * 100.0

        hits20 = sorted_top[:, :20] == tgt_sub
        rec20_u[u0:u1] = np.any(hits20, axis=1).astype(np.float64) * 100.0
        r20 = np.where(hits20)
        ndcg20_u[u0 + r20[0]] = (1.0 / np.log2(r20[1] + 2.0)) * 100.0

    tot_t = time.time() - t0
    u_vecs = {"Recall@10": rec10_u, "NDCG@10": ndcg10_u, "Recall@20": rec20_u, "NDCG@20": ndcg20_u}
    summary = {
        "time_sec": round(tot_t, 3),
        "Recall@10": round(float(np.mean(rec10_u)), 4),
        "NDCG@10": round(float(np.mean(ndcg10_u)), 4),
        "Recall@20": round(float(np.mean(rec20_u)), 4),
        "NDCG@20": round(float(np.mean(ndcg20_u)), 4),
    }
    return summary, u_vecs


def run_bspm_turbocf(sequences, num_items, sharpen_w, power_p, batch_u=4000):
    """
    BSPM (SIGIR'23) / Turbo-CF (SIGIR'24) polynomial graph filter:
    Blurring: R_tilde = D_u^{-0.5} R D_i^{-0.5}, P_tilde = R_tilde^T R_tilde
    Sharpening (1st-order backward heat ODE): S = R (P_tilde + sharpen_w * (P_tilde - P_tilde^2))
    Evaluated associatively without materializing dense |I|x|I|!
    """
    t0 = time.time()
    n_users = len(sequences)
    u_r, u_c = [], []
    test_target = np.zeros(n_users, dtype=np.int32)
    seen_sets = []
    for u, seq in enumerate(sequences):
        tr = seq[:-1]
        test_target[u] = seq[-1][1]
        its = [x[1] for x in tr]
        seen_sets.append(set(its))
        uniq = list(set(its))
        u_r.extend([u] * len(uniq))
        u_c.extend(uniq)

    R = sp.csr_matrix((np.ones(len(u_r), dtype=np.float32), (u_r, u_c)), shape=(n_users, num_items), dtype=np.float32)
    d_u = np.maximum(np.asarray(R.sum(axis=1)).ravel(), 1.0)
    d_i = np.maximum(np.asarray(R.sum(axis=0)).ravel(), 1.0)
    Rt = sp.diags(np.power(d_u, -power_p).astype(np.float32)) @ R @ sp.diags(np.power(d_i, -power_p).astype(np.float32))

    rec10_u = np.zeros(n_users, dtype=np.float64)
    ndcg10_u = np.zeros(n_users, dtype=np.float64)
    rec20_u = np.zeros(n_users, dtype=np.float64)
    ndcg20_u = np.zeros(n_users, dtype=np.float64)

    for u0 in range(0, n_users, batch_u):
        u1 = min(n_users, u0 + batch_u)
        Rb = R[u0:u1]
        # z1 = Rb @ P_tilde = (Rb @ Rt^T) @ Rt
        z1 = ((Rb @ Rt.T) @ Rt).toarray()
        if sharpen_w > 0:
            z2 = ((sp.csr_matrix(z1) @ Rt.T) @ Rt).toarray()
            sub_s = (z1 + sharpen_w * (z1 - z2)).astype(np.float32)
        else:
            sub_s = z1.astype(np.float32)
        for u in range(u0, u1):
            sub_s[u - u0, list(seen_sets[u])] = -1e9
        top_idx = np.argpartition(-sub_s, 20, axis=1)[:, :20]
        r_idx = np.arange(u1 - u0)[:, None]
        ord_idx = np.argsort(-sub_s[r_idx, top_idx], axis=1)
        sorted_top = top_idx[r_idx, ord_idx]
        tgt_sub = test_target[u0:u1, None]

        hits10 = sorted_top[:, :10] == tgt_sub
        rec10_u[u0:u1] = np.any(hits10, axis=1).astype(np.float64) * 100.0
        r10 = np.where(hits10)
        ndcg10_u[u0 + r10[0]] = (1.0 / np.log2(r10[1] + 2.0)) * 100.0

        hits20 = sorted_top[:, :20] == tgt_sub
        rec20_u[u0:u1] = np.any(hits20, axis=1).astype(np.float64) * 100.0
        r20 = np.where(hits20)
        ndcg20_u[u0 + r20[0]] = (1.0 / np.log2(r20[1] + 2.0)) * 100.0

    tot_t = time.time() - t0
    u_vecs = {"Recall@10": rec10_u, "NDCG@10": ndcg10_u, "Recall@20": rec20_u, "NDCG@20": ndcg20_u}
    summary = {
        "time_sec": round(tot_t, 3),
        "Recall@10": round(float(np.mean(rec10_u)), 4),
        "NDCG@10": round(float(np.mean(ndcg10_u)), 4),
        "Recall@20": round(float(np.mean(rec20_u)), 4),
        "NDCG@20": round(float(np.mean(ndcg20_u)), 4),
    }
    return summary, u_vecs


def run_time_itemknn_and_stan(sequences, num_items, tau_days, tau_pos, k_nbr=100, mode="TimeItemKNN", batch_u=4000):
    """
    Time-Decayed ItemKNN & STAN (SIGIR'19) neighborhood baselines (leakage-free).
    - TimeItemKNN: time-decayed item co-occurrence cosine similarity + top-K pruning
    - STAN: session-to-session cosine neighborhood with position decay (lambda1),
            session recency decay (lambda2), and item-distance weighting (lambda3).
    """
    t0 = time.time()
    n_users = len(sequences)
    test_target = np.zeros(n_users, dtype=np.int32)
    seen_sets = []

    if mode == "TimeItemKNN":
        p_src, p_dst, p_w = [], [], []
        q_r, q_c, q_w = [], [], []
        for u, seq in enumerate(sequences):
            tr = seq[:-1]
            test_target[u] = seq[-1][1]
            seen_sets.append(set(x[1] for x in tr))
            tr_w = tr[-35:]
            m = len(tr_w)
            ts = np.array([x[0] for x in tr_w], dtype=np.float64) / 86400.0
            its = np.array([x[1] for x in tr_w], dtype=np.int32)
            dt_q = np.maximum(0.0, ts[-1] - ts)
            pos_q = np.arange(m - 1, -1, -1, dtype=np.float64)
            wq = np.exp(-dt_q / max(tau_days, 1e-6)) * np.exp(-pos_q / max(tau_pos, 1e-6))
            q_r.append(np.full(m, u, dtype=np.int32))
            q_c.append(its)
            q_w.append(wq.astype(np.float32))
            for j in range(1, m):
                for k in range(max(0, j - 15), j):
                    dt = max(0.0, ts[j] - ts[k])
                    w = math.exp(-dt / max(tau_days, 1e-6)) * math.exp(-(j - k) / max(tau_pos, 1e-6))
                    p_src.append(its[k])
                    p_dst.append(its[j])
                    p_w.append(w)

        C = sp.csr_matrix((np.asarray(p_w, dtype=np.float32), (np.asarray(p_src, dtype=np.int32), np.asarray(p_dst, dtype=np.int32))), shape=(num_items, num_items), dtype=np.float32)
        row_n = np.maximum(np.sqrt(np.asarray(C.multiply(C).sum(axis=1)).ravel()), 1e-8)
        col_n = np.maximum(np.sqrt(np.asarray(C.multiply(C).sum(axis=0)).ravel()), 1e-8)
        S_mat = sp.diags((1.0 / row_n).astype(np.float32)) @ C @ sp.diags((1.0 / col_n).astype(np.float32))
        # Keep top-K neighbors per row
        S_lil = S_mat.tocsr()
        rows_k, cols_k, vals_k = [], [], []
        for i in range(num_items):
            s_idx, e_idx = S_lil.indptr[i], S_lil.indptr[i + 1]
            if e_idx > s_idx:
                c_i = S_lil.indices[s_idx:e_idx]
                v_i = S_lil.data[s_idx:e_idx]
                if len(v_i) > k_nbr:
                    top_k = np.argpartition(-v_i, k_nbr)[:k_nbr]
                    c_i, v_i = c_i[top_k], v_i[top_k]
                rows_k.append(np.full(len(c_i), i, dtype=np.int32))
                cols_k.append(c_i)
                vals_k.append(v_i)
        W_knn = sp.csr_matrix((np.concatenate(vals_k), (np.concatenate(rows_k), np.concatenate(cols_k))), shape=(num_items, num_items), dtype=np.float32)
        Q = sp.csr_matrix((np.concatenate(q_w), (np.concatenate(q_r), np.concatenate(q_c))), shape=(n_users, num_items), dtype=np.float32)

        rec10_u = np.zeros(n_users, dtype=np.float64)
        ndcg10_u = np.zeros(n_users, dtype=np.float64)
        rec20_u = np.zeros(n_users, dtype=np.float64)
        ndcg20_u = np.zeros(n_users, dtype=np.float64)
        for u0 in range(0, n_users, batch_u):
            u1 = min(n_users, u0 + batch_u)
            sub_s = (Q[u0:u1] @ W_knn).toarray().astype(np.float32)
            for u in range(u0, u1):
                sub_s[u - u0, list(seen_sets[u])] = -1e9
            top_idx = np.argpartition(-sub_s, 20, axis=1)[:, :20]
            r_idx = np.arange(u1 - u0)[:, None]
            ord_idx = np.argsort(-sub_s[r_idx, top_idx], axis=1)
            sorted_top = top_idx[r_idx, ord_idx]
            tgt_sub = test_target[u0:u1, None]

            hits10 = sorted_top[:, :10] == tgt_sub
            rec10_u[u0:u1] = np.any(hits10, axis=1).astype(np.float64) * 100.0
            r10 = np.where(hits10)
            ndcg10_u[u0 + r10[0]] = (1.0 / np.log2(r10[1] + 2.0)) * 100.0

            hits20 = sorted_top[:, :20] == tgt_sub
            rec20_u[u0:u1] = np.any(hits20, axis=1).astype(np.float64) * 100.0
            r20 = np.where(hits20)
            ndcg20_u[u0 + r20[0]] = (1.0 / np.log2(r20[1] + 2.0)) * 100.0
    else:
        # STAN (SIGIR'19): Session-level recency-weighted neighborhood with top-K neighbor sessions
        u_r, u_c, u_w_q, u_w_h = [], [], [], []
        last_ts = np.zeros(n_users, dtype=np.float64)
        for u, seq in enumerate(sequences):
            tr = seq[:-1]
            test_target[u] = seq[-1][1]
            seen_sets.append(set(x[1] for x in tr))
            tr_w = tr[-35:]
            m = len(tr_w)
            ts = np.array([x[0] for x in tr_w], dtype=np.float64) / 86400.0
            its = np.array([x[1] for x in tr_w], dtype=np.int32)
            last_ts[u] = ts[-1]
            pos_rev = np.arange(m - 1, -1, -1, dtype=np.float64)
            dt_q = np.maximum(0.0, ts[-1] - ts)
            wq = np.exp(-pos_rev / max(tau_pos, 1e-6)) * np.exp(-dt_q / max(tau_days, 1e-6))
            wh = np.exp(-pos_rev / max(2.0 * tau_pos, 1e-6))
            u_r.append(np.full(m, u, dtype=np.int32))
            u_c.append(its)
            u_w_q.append(wq.astype(np.float32))
            u_w_h.append(wh.astype(np.float32))

        Q = sp.csr_matrix((np.concatenate(u_w_q), (np.concatenate(u_r), np.concatenate(u_c))), shape=(n_users, num_items), dtype=np.float32)
        H = sp.csr_matrix((np.concatenate(u_w_h), (np.concatenate(u_r), np.concatenate(u_c))), shape=(n_users, num_items), dtype=np.float32)
        # Cosine normalize rows
        qn = np.maximum(np.sqrt(np.asarray(Q.multiply(Q).sum(axis=1)).ravel()), 1e-8)
        hn = np.maximum(np.sqrt(np.asarray(H.multiply(H).sum(axis=1)).ravel()), 1e-8)
        Q_n = sp.diags((1.0 / qn).astype(np.float32)) @ Q
        H_n = sp.diags((1.0 / hn).astype(np.float32)) @ H
        # Session recency weight: global max_t - last_ts[v]
        max_t = float(np.max(last_ts))
        rec_w = np.exp(-np.maximum(0.0, max_t - last_ts) / max(10.0 * tau_days, 1.0)).astype(np.float32)

        rec10_u = np.zeros(n_users, dtype=np.float64)
        ndcg10_u = np.zeros(n_users, dtype=np.float64)
        rec20_u = np.zeros(n_users, dtype=np.float64)
        ndcg20_u = np.zeros(n_users, dtype=np.float64)
        b_u = 1000
        for u0 in range(0, n_users, b_u):
            u1 = min(n_users, u0 + b_u)
            sim = (Q_n[u0:u1] @ H_n.T).toarray()  # (b, n_users)
            # Zero out self-similarity
            for idx_b, u in enumerate(range(u0, u1)):
                sim[idx_b, u] = 0.0
            sim *= rec_w[None, :]
            # Keep top-k_nbr similar sessions per user
            k_eff = min(k_nbr, n_users - 1)
            top_v = np.argpartition(-sim, k_eff, axis=1)[:, :k_eff]
            r_b = np.arange(u1 - u0)[:, None]
            vals_v = sim[r_b, top_v]
            W_u = sp.csr_matrix(
                (vals_v.ravel().astype(np.float32), (np.repeat(np.arange(u1 - u0), k_eff), top_v.ravel())),
                shape=(u1 - u0, n_users),
                dtype=np.float32,
            )
            sub_s = (W_u @ H).toarray().astype(np.float32)
            for u in range(u0, u1):
                sub_s[u - u0, list(seen_sets[u])] = -1e9
            top_idx = np.argpartition(-sub_s, 20, axis=1)[:, :20]
            r_idx = np.arange(u1 - u0)[:, None]
            ord_idx = np.argsort(-sub_s[r_idx, top_idx], axis=1)
            sorted_top = top_idx[r_idx, ord_idx]
            tgt_sub = test_target[u0:u1, None]

            hits10 = sorted_top[:, :10] == tgt_sub
            rec10_u[u0:u1] = np.any(hits10, axis=1).astype(np.float64) * 100.0
            r10 = np.where(hits10)
            ndcg10_u[u0 + r10[0]] = (1.0 / np.log2(r10[1] + 2.0)) * 100.0

            hits20 = sorted_top[:, :20] == tgt_sub
            rec20_u[u0:u1] = np.any(hits20, axis=1).astype(np.float64) * 100.0
            r20 = np.where(hits20)
            ndcg20_u[u0 + r20[0]] = (1.0 / np.log2(r20[1] + 2.0)) * 100.0

    tot_t = time.time() - t0
    u_vecs = {"Recall@10": rec10_u, "NDCG@10": ndcg10_u, "Recall@20": rec20_u, "NDCG@20": ndcg20_u}
    summary = {
        "time_sec": round(tot_t, 3),
        "Recall@10": round(float(np.mean(rec10_u)), 4),
        "NDCG@10": round(float(np.mean(ndcg10_u)), 4),
        "Recall@20": round(float(np.mean(rec20_u)), 4),
        "NDCG@20": round(float(np.mean(ndcg20_u)), 4),
    }
    return summary, u_vecs


def run_all_closed_form_baselines():
    out = {}
    for ds_name in DATASET_PATHS.keys():
        print("\n" + "=" * 72)
        print(f"E1 CLOSED-FORM & NEIGHBORHOOD BASELINES: {ds_name}")
        print("=" * 72)
        seqs, n_u, n_i = load_dataset(ds_name)
        val_seqs = build_val_sequences(seqs)
        is_fine = ds_name in FINE_TS_DATASETS
        feats_te = build_cf_features(seqs, n_i, W=15, H=35, use_target_tnow=False)
        feats_val = build_cf_features(val_seqs, n_i, W=15, H=35, use_target_tnow=False)
        tau0 = feats_te["tau0"]
        ds_res = {}

        # 1. Pop
        t0 = time.time()
        ones = np.ones_like(feats_te["prof_dt_tr"], dtype=np.float32)
        R = sp.csr_matrix((ones, (feats_te["prof_u"], feats_te["prof_i"])), shape=(n_u, n_i), dtype=np.float32)
        pop = np.asarray(R.sum(axis=0)).ravel()
        ds_res["Pop"], _ = evaluate_score_matrix(np.tile(pop[None, :], (n_u, 1)), feats_te["test_target"], feats_te["seen_sets"], time.time() - t0)
        print(f"  Pop          | R@10={ds_res['Pop']['Recall@10']:6.3f} | N@10={ds_res['Pop']['NDCG@10']:6.3f} | t={ds_res['Pop']['time_sec']:.2f}s")

        # 2. GF-CF (power_p=0.5, sharpen_w=0.0)
        ds_res["GF-CF"], _ = run_bspm_turbocf(seqs, n_i, sharpen_w=0.0, power_p=0.5)
        print(f"  GF-CF        | R@10={ds_res['GF-CF']['Recall@10']:6.3f} | N@10={ds_res['GF-CF']['NDCG@10']:6.3f} | t={ds_res['GF-CF']['time_sec']:.2f}s")

        # 3. BSPM / Turbo-CF (tune sharpen_w and power_p on val)
        best_cfg, best_v = (0.3, 0.5), -1.0
        for sw in (0.1, 0.3, 0.6):
            for pp in (0.4, 0.5):
                m_v, _ = run_bspm_turbocf(val_seqs, n_i, sharpen_w=sw, power_p=pp)
                if m_v["NDCG@10"] > best_v:
                    best_v, best_cfg = m_v["NDCG@10"], (sw, pp)
        ds_res["BSPM"], _ = run_bspm_turbocf(seqs, n_i, sharpen_w=best_cfg[0], power_p=best_cfg[1])
        ds_res["BSPM"]["best_cfg"] = {"sharpen_w": best_cfg[0], "power_p": best_cfg[1]}
        print(f"  BSPM         | R@10={ds_res['BSPM']['Recall@10']:6.3f} | N@10={ds_res['BSPM']['NDCG@10']:6.3f} | cfg={best_cfg}")

        # 4. EASE (tune reg_weight on val)
        best_l2, best_v = 500.0, -1.0
        ones_v = np.ones_like(feats_val["prof_dt_tr"], dtype=np.float32)
        for l2 in (200.0, 500.0, 1000.0):
            Pv, tv = invert_gram_fast(ones_v, feats_val, l2)
            Qv = sp.csr_matrix((ones_v, (feats_val["prof_u"], feats_val["prof_i"])), shape=(feats_val["n_users"], n_i), dtype=np.float32)
            # Use batched evaluation via core
            from core import eval_cf_batched
            m_v, _ = eval_cf_batched(Pv, tv, ones_v, None, feats_val, d_mix=0.0, p_gam=0.0)
            del Pv; gc.collect()
            if m_v["NDCG@10"] > best_v:
                best_v, best_l2 = m_v["NDCG@10"], l2
        Pe, te_t = invert_gram_fast(ones, feats_te, best_l2)
        from core import eval_cf_batched
        ds_res["EASE"], _ = eval_cf_batched(Pe, te_t, ones, None, feats_te, d_mix=0.0, p_gam=0.0)
        ds_res["EASE"]["best_cfg"] = {"reg_weight": best_l2}
        del Pe; gc.collect()
        print(f"  EASE         | R@10={ds_res['EASE']['Recall@10']:6.3f} | N@10={ds_res['EASE']['NDCG@10']:6.3f} | l2={best_l2}")

        # 5. S-Walk (tune alpha_decay, beta_step, gamma_mix on val)
        best_cfg, best_v = (3.0, 3.0, 0.5), -1.0
        for ad in (2.0, 4.0):
            for gm in (0.3, 0.6, 0.8):
                m_v, _ = run_swalk(val_seqs, n_i, alpha_decay=ad, beta_step=ad, gamma_mix=gm)
                if m_v["NDCG@10"] > best_v:
                    best_v, best_cfg = m_v["NDCG@10"], (ad, ad, gm)
        ds_res["S-Walk"], _ = run_swalk(seqs, n_i, alpha_decay=best_cfg[0], beta_step=best_cfg[1], gamma_mix=best_cfg[2])
        ds_res["S-Walk"]["best_cfg"] = {"alpha": best_cfg[0], "beta": best_cfg[1], "gamma": best_cfg[2]}
        print(f"  S-Walk       | R@10={ds_res['S-Walk']['Recall@10']:6.3f} | N@10={ds_res['S-Walk']['NDCG@10']:6.3f} | cfg={best_cfg}")

        # 6. Time-ItemKNN (tune tau_mult, tau_pos on val)
        best_cfg, best_v = (3.0, 3.0), -1.0
        for sm in (1.0, 3.0, 10.0):
            for tp in (2.5, 5.0):
                m_v, _ = run_time_itemknn_and_stan(val_seqs, n_i, tau_days=sm * tau0, tau_pos=tp, k_nbr=100, mode="TimeItemKNN")
                if m_v["NDCG@10"] > best_v:
                    best_v, best_cfg = m_v["NDCG@10"], (sm, tp)
        ds_res["Time-ItemKNN"], _ = run_time_itemknn_and_stan(seqs, n_i, tau_days=best_cfg[0] * tau0, tau_pos=best_cfg[1], k_nbr=100, mode="TimeItemKNN")
        ds_res["Time-ItemKNN"]["best_cfg"] = {"tau_mult": best_cfg[0], "tau_pos": best_cfg[1]}
        print(f"  Time-ItemKNN | R@10={ds_res['Time-ItemKNN']['Recall@10']:6.3f} | N@10={ds_res['Time-ItemKNN']['NDCG@10']:6.3f} | cfg={best_cfg}")

        # 7. STAN (tune tau_mult, tau_pos on val)
        best_cfg, best_v = (3.0, 3.0), -1.0
        for sm in (3.0, 20.0):
            for tp in (2.0, 5.0):
                m_v, _ = run_time_itemknn_and_stan(val_seqs, n_i, tau_days=sm * tau0, tau_pos=tp, k_nbr=100, mode="STAN")
                if m_v["NDCG@10"] > best_v:
                    best_v, best_cfg = m_v["NDCG@10"], (sm, tp)
        ds_res["STAN"], _ = run_time_itemknn_and_stan(seqs, n_i, tau_days=best_cfg[0] * tau0, tau_pos=best_cfg[1], k_nbr=100, mode="STAN")
        ds_res["STAN"]["best_cfg"] = {"tau_mult": best_cfg[0], "tau_pos": best_cfg[1]}
        print(f"  STAN         | R@10={ds_res['STAN']['Recall@10']:6.3f} | N@10={ds_res['STAN']['NDCG@10']:6.3f} | cfg={best_cfg}")

        # 8. SLIST Official (tune reg, tau_pos, alpha_mix on val)
        best_cfg, best_v = (250.0, 4.0, 0.6), -1.0
        for reg in (150.0, 300.0):
            for tp in (3.0, 6.0):
                for am in (0.4, 0.7):
                    m_v, _ = run_slist_official(val_seqs, n_i, reg_weight=reg, tau_pos=tp, alpha_mix=am)
                    if m_v["NDCG@10"] > best_v:
                        best_v, best_cfg = m_v["NDCG@10"], (reg, tp, am)
        ds_res["SLIST_Official"], _ = run_slist_official(seqs, n_i, reg_weight=best_cfg[0], tau_pos=best_cfg[1], alpha_mix=best_cfg[2])
        ds_res["SLIST_Official"]["best_cfg"] = {"reg": best_cfg[0], "tau_pos": best_cfg[1], "alpha_mix": best_cfg[2]}
        print(f"  SLIST_Off.   | R@10={ds_res['SLIST_Official']['Recall@10']:6.3f} | N@10={ds_res['SLIST_Official']['NDCG@10']:6.3f} | cfg={best_cfg}")

        # 9. TALE Official (WSDM'25 exact single-target + clipped exp + causal trend-aware norm!)
        max_len_tale = 50
        win_days = 14.0 if is_fine else 180.0
        tc_val = compute_causal_trend_counts(val_seqs, window_days=win_days)
        tc_te = compute_causal_trend_counts(seqs, window_days=win_days)
        best_cfg, best_v = (200.0, 3.0 * tau0, 0.1, -0.05, 2.0), -1.0
        tau_cands = [0.5, 10.0, 100.0] if not is_fine else [max(tau0, 1e-4), 3.0 * tau0, 0.5]
        reg_cands = (200.0, 500.0) if ds_name == "Amazon_Sports" else (100.0, 200.0, 500.0)
        beta_cands = (-0.01, -0.15)
        for reg in reg_cands:
            for t_tr in tau_cands:
                for c_fl in (0.05, 0.4):
                    for beta_t in beta_cands:
                        res_taus = run_tale_official(val_seqs, n_i, max_len_tale, reg, t_tr, c_fl, beta_t, [1.5, 3.0, 6.0], tc_val)
                        for t_inf, (m_v, _) in res_taus.items():
                            if m_v["NDCG@10"] > best_v:
                                best_v, best_cfg = m_v["NDCG@10"], (reg, t_tr, c_fl, beta_t, t_inf)
        ds_res["TALE_Official"], _ = run_tale_official(seqs, n_i, max_len_tale, *best_cfg, tc_te)
        ds_res["TALE_Official"]["best_cfg"] = {
            "reg_weight": best_cfg[0], "tau_train": best_cfg[1], "c": best_cfg[2], "beta": best_cfg[3], "tau_inf": best_cfg[4], "window_days": win_days
        }
        print(f"  TALE_Off.    | R@10={ds_res['TALE_Official']['Recall@10']:6.3f} | N@10={ds_res['TALE_Official']['NDCG@10']:6.3f} | cfg={best_cfg}", flush=True)

        out[ds_name] = ds_res
        # Save incrementally after every dataset
        with open(os.path.join(P0_RES_DIR, "e1_closed_form_results.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)

    print("\nSaved e1_closed_form_results.json!")


if __name__ == "__main__":
    run_all_closed_form_baselines()
