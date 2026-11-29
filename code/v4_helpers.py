"""
Shared WDDM-safe closed-form TALE helpers for V4 Stage 1 & Stage 2.
Prevents Windows WDDM Shared GPU Memory thrashing on 4.0 GiB GPUs by routing
|I| > 10,000 Cholesky factorization + P storage to fast multithreaded CPU LAPACK
(in-place F-contiguous G.T spotrf/spotri + block symmetrization) while keeping
only small sparse/batch products on CUDA.
"""
import gc
import time
import math
import numpy as np
import scipy.sparse as sp
from scipy.linalg import lapack
import torch

from core import (
    eval_temporal_kernel,
    damped_osc_factor,
    _csr_to_torch_gpu,
)
from run_v3_part1_experiments import (
    preextract_tale_pairs_with_pos,
    free_gram,
    build_X_inf_fast,
    eval_with_gram,
)
from run_v3_part2_p03_repeat_baselines import (
    score_metrics_from_matrix,
    pack_summary,
)


def cpu_sym_spd_inverse(G):
    """Exact in-place CPU float32 SPD inverse via symmetric G.T F-contiguous view."""
    n = G.shape[0]
    c_f, info = lapack.spotrf(G.T, lower=False, clean=False, overwrite_a=True)
    if info != 0:
        raise RuntimeError(f"lapack.spotrf failed info={info}")
    P, info = lapack.spotri(c_f, lower=False, overwrite_c=True)
    if info != 0:
        raise RuntimeError(f"lapack.spotri failed info={info}")
    del c_f
    blk = 2048
    for i in range(0, n, blk):
        i1 = min(n, i + blk)
        if i1 < n:
            P[i1:, i:i1] = P[i:i1, i1:].T
        sub = P[i:i1, i:i1]
        ti, tj = np.tril_indices(i1 - i, -1)
        sub[ti, tj] = sub[tj, ti]
    # Return P.T: bitwise identical symmetric matrix with C_CONTIGUOUS=True (11x faster CSR @ P!)
    return P.T


def fit_tale_gram_safe(pre, num_items, reg_weight, beta, w_src_raw, gpu_thresh=10000):
    """
    Compute exact P = (S^T S + reg*I)^{-1} and K = S^T T once:
      - |I| <= gpu_thresh: Cholesky + P on GPU (0.1-0.5s, well inside 4GB VRAM)
      - |I| >  gpu_thresh: CPU LAPACK spotrf/spotri + keep P_np on CPU (no WDDM spillover!)
    """
    w_src = w_src_raw.copy()
    if abs(beta) > 1e-12:
        w_src = w_src * np.power(pre["src_cnt"], beta)
        w_tgt = np.power(pre["tgt_cnt"], beta)
    else:
        w_tgt = np.ones_like(pre["tgt_cnt"])

    S = sp.csr_matrix(
        (w_src.astype(np.float32), (pre["src_rows"], pre["src_cols"])),
        shape=(pre["idx_count"], num_items),
        dtype=np.float32,
    )
    T = sp.csr_matrix(
        (w_tgt.astype(np.float32), (pre["tgt_rows"], pre["tgt_cols"])),
        shape=(pre["idx_count"], num_items),
        dtype=np.float32,
    )
    G = (S.T @ S).toarray()
    G[np.arange(num_items), np.arange(num_items)] += np.float32(reg_weight)
    K_sp = (S.T @ T).tocsr()
    del S, T

    use_gpu_p = torch.cuda.is_available() and num_items <= gpu_thresh
    if use_gpu_p:
        G_t = torch.from_numpy(G).to(device="cuda", dtype=torch.float32)
        del G
        L_t = torch.linalg.cholesky(G_t)
        del G_t
        P_g = torch.cholesky_inverse(L_t)
        del L_t
        P_np = None
    else:
        P_np = cpu_sym_spd_inverse(G)
        del G
        P_g = None

    if torch.cuda.is_available():
        k_arr = K_sp.toarray().astype(np.float32, copy=False)
        K_dense_g = torch.from_numpy(k_arr).to(device="cuda", dtype=torch.float32)
        del k_arr
    else:
        K_dense_g = None
    return P_np, P_g, K_sp, K_dense_g


def prebuild_seen_batches(seen_sets, batch_u):
    """Precompute host int64 (row, col) arrays per user batch for zero-overhead GPU masking."""
    n_u = len(seen_sets)
    batches = []
    for u0 in range(0, n_u, batch_u):
        u1 = min(n_u, u0 + batch_u)
        mr, mc = [], []
        for u in range(u0, u1):
            ss = seen_sets[u]
            if ss:
                mr.extend([u - u0] * len(ss))
                mc.extend(ss)
        if mr:
            batches.append((np.asarray(mr, dtype=np.int64), np.asarray(mc, dtype=np.int64)))
        else:
            batches.append((None, None))
    return batches


def _metrics_from_topk20(tk_np, tgt_sub):
    """Exact Recall@10, NDCG@10, Recall@20, NDCG@20 from (B, 20) top item IDs."""
    eq20 = tk_np == tgt_sub
    eq10 = eq20[:, :10]
    has10 = eq10.any(axis=1)
    r10 = has10.astype(np.float64) * 100.0
    n10 = np.where(has10, 100.0 / np.log2(np.argmax(eq10, axis=1) + 2.0), 0.0)
    has20 = eq20.any(axis=1)
    r20 = has20.astype(np.float64) * 100.0
    n20 = np.where(has20, 100.0 / np.log2(np.argmax(eq20, axis=1) + 2.0), 0.0)
    return r10, n10, r20, n20


def _score_gpu_batch(sub_g, tgt_sub, mr_np, mc_np, eval_unmasked=False):
    """Score one GPU score matrix batch for Unmasked (optional) and Masked Recall/NDCG."""
    un_res = None
    if eval_unmasked:
        _, tk_u = torch.topk(sub_g, 20, dim=1)
        un_res = _metrics_from_topk20(tk_u.cpu().numpy(), tgt_sub)
        del tk_u
    if mr_np is not None:
        sub_g[
            torch.from_numpy(mr_np).to(device="cuda", non_blocking=False),
            torch.from_numpy(mc_np).to(device="cuda", non_blocking=False),
        ] = -1e9
    _, tk_m = torch.topk(sub_g, 20, dim=1)
    m_res = _metrics_from_topk20(tk_m.cpu().numpy(), tgt_sub)
    del tk_m
    return m_res, un_res


def build_W_dense_fast(P_np, P_g, K_dense_g, chunk_rows=1024):
    """
    Precompute full W = P @ K once per (P, K) so multi-tau_q loops skip repeated
    XP @ K_dense_g products completely. Returns (W_np_or_None, W_g_or_None).
    """
    if K_dense_g is None:
        return None, None
    if P_g is not None:
        return None, torch.mm(P_g, K_dense_g)
    n_i = P_np.shape[0]
    W_np = np.empty((n_i, n_i), dtype=np.float32)
    for r0 in range(0, n_i, chunk_rows):
        r1 = min(n_i, r0 + chunk_rows)
        p_c = torch.from_numpy(P_np[r0:r1]).to(device="cuda", dtype=torch.float32)
        w_c = torch.mm(p_c, K_dense_g)
        W_np[r0:r1] = w_c.cpu().numpy()
        del p_c, w_c
    return W_np, None


def eval_with_gram_fast(
    P_np,
    P_g,
    K_sp,
    K_dense_g,
    X_inf,
    test_target,
    seen_sets,
    num_items,
    eval_unmasked=False,
    seen_batches=None,
):
    """Drop-in dense-cuBLAS replacement for eval_with_gram; returns (mn10, mr10), (un10, ur10)."""
    n_u = X_inf.shape[0]
    b_u = 1500 if num_items > 10000 else 3000
    if seen_batches is None:
        seen_batches = prebuild_seen_batches(seen_sets, b_u)

    mn10 = np.zeros(n_u, dtype=np.float64)
    mr10 = np.zeros(n_u, dtype=np.float64)
    un10 = np.zeros(n_u, dtype=np.float64) if eval_unmasked else None
    ur10 = np.zeros(n_u, dtype=np.float64) if eval_unmasked else None
    use_cuda = torch.cuda.is_available() and K_dense_g is not None

    for bi, u0 in enumerate(range(0, n_u, b_u)):
        u1 = min(n_u, u0 + b_u)
        tgt_sub = test_target[u0:u1, None]
        if use_cuda:
            if P_g is not None:
                Xb_g = _csr_to_torch_gpu(X_inf[u0:u1])
                XP_g = torch.sparse.mm(Xb_g, P_g)
                del Xb_g
            else:
                XP_g = torch.from_numpy((X_inf[u0:u1] @ P_np).astype(np.float32, copy=False)).to("cuda")
            sub_g = torch.mm(XP_g, K_dense_g)
            del XP_g
            mr_np, mc_np = seen_batches[bi]
            (r10m, n10m, _, _), un_res = _score_gpu_batch(sub_g, tgt_sub, mr_np, mc_np, eval_unmasked)
            del sub_g
            mr10[u0:u1], mn10[u0:u1] = r10m, n10m
            if eval_unmasked:
                ur10[u0:u1], un10[u0:u1] = un_res[0], un_res[1]
        else:
            sub_s = (K_sp.T.tocsr() @ (X_inf[u0:u1] @ P_np).T).T.astype(np.float32, copy=False)
            if eval_unmasked:
                ur10[u0:u1], un10[u0:u1], _, _ = score_metrics_from_matrix(sub_s, tgt_sub, seen_sets[u0:u1], mask_seen=False)
            mr10[u0:u1], mn10[u0:u1], _, _ = score_metrics_from_matrix(sub_s, tgt_sub, seen_sets[u0:u1], mask_seen=True)

    return (mn10, mr10), (un10, ur10)


def eval_with_W_fast(
    W_np,
    W_g,
    X_inf,
    test_target,
    seen_sets,
    num_items,
    eval_unmasked=False,
    seen_batches=None,
):
    """Evaluate queries against precomputed W = P @ K; returns (mn10, mr10), (un10, ur10)."""
    n_u = X_inf.shape[0]
    b_u = 1500 if num_items > 10000 else 3000
    if seen_batches is None:
        seen_batches = prebuild_seen_batches(seen_sets, b_u)

    mn10 = np.zeros(n_u, dtype=np.float64)
    mr10 = np.zeros(n_u, dtype=np.float64)
    un10 = np.zeros(n_u, dtype=np.float64) if eval_unmasked else None
    ur10 = np.zeros(n_u, dtype=np.float64) if eval_unmasked else None

    for bi, u0 in enumerate(range(0, n_u, b_u)):
        u1 = min(n_u, u0 + b_u)
        tgt_sub = test_target[u0:u1, None]
        if W_g is not None:
            Xb_g = _csr_to_torch_gpu(X_inf[u0:u1])
            sub_g = torch.sparse.mm(Xb_g, W_g)
            del Xb_g
        else:
            sub_cpu = (X_inf[u0:u1] @ W_np).astype(np.float32, copy=False)
            sub_g = torch.from_numpy(sub_cpu).to("cuda")
            del sub_cpu
        mr_np, mc_np = seen_batches[bi]
        (r10m, n10m, _, _), un_res = _score_gpu_batch(sub_g, tgt_sub, mr_np, mc_np, eval_unmasked)
        del sub_g
        mr10[u0:u1], mn10[u0:u1] = r10m, n10m
        if eval_unmasked:
            ur10[u0:u1], un10[u0:u1] = un_res[0], un_res[1]

    return (mn10, mr10), (un10, ur10)


def run_tale_kernel_safe(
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
    pre=None,
):
    """WDDM-safe unified TALE fit + Masked/Unmasked evaluation (exact match to run_tale_kernel_unified)."""
    t0 = time.time()
    n_users = len(sequences)
    if pre is None:
        pre = preextract_tale_pairs_with_pos(sequences, max_seq_len, trend_counts)
    w_src_raw = eval_temporal_kernel(pre["src_dt"], tau_train, kernel_name, k_param)
    if osc_cfg is not None:
        w_src_raw = w_src_raw * damped_osc_factor(
            pre["src_dt"],
            osc_cfg["periods"],
            osc_cfg["betas"],
            kappa=osc_cfg.get("kappa", 2.5),
            envelope_only=osc_cfg.get("envelope_only", False),
        )
    P_np, P_g, K_sp, K_dense_g = fit_tale_gram_safe(pre, num_items, reg_weight, beta, w_src_raw)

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

    m_r10, m_n10, m_r20, m_n20 = np.zeros(n_users), np.zeros(n_users), np.zeros(n_users), np.zeros(n_users)
    u_r10, u_n10, u_r20, u_n20 = (np.zeros(n_users), np.zeros(n_users), np.zeros(n_users), np.zeros(n_users)) if eval_unmasked else (None, None, None, None)

    b_u = 1500 if num_items > 10000 else 3000
    seen_batches = prebuild_seen_batches(seen_sets, b_u)
    use_cuda = torch.cuda.is_available() and K_dense_g is not None
    for bi, u0 in enumerate(range(0, n_users, b_u)):
        u1 = min(n_users, u0 + b_u)
        tgt_sub = test_target[u0:u1, None]
        if use_cuda:
            if P_g is not None:
                Xb_g = _csr_to_torch_gpu(X_inf[u0:u1])
                XP_g = torch.sparse.mm(Xb_g, P_g)
                del Xb_g
            else:
                XP_g = torch.from_numpy((X_inf[u0:u1] @ P_np).astype(np.float32, copy=False)).to("cuda")
            sub_g = torch.mm(XP_g, K_dense_g)
            del XP_g
            mr_np, mc_np = seen_batches[bi]
            (m_r10[u0:u1], m_n10[u0:u1], m_r20[u0:u1], m_n20[u0:u1]), un_res = _score_gpu_batch(
                sub_g, tgt_sub, mr_np, mc_np, eval_unmasked
            )
            del sub_g
            if eval_unmasked:
                u_r10[u0:u1], u_n10[u0:u1], u_r20[u0:u1], u_n20[u0:u1] = un_res
        else:
            sub_s = (K_sp.T.tocsr() @ (X_inf[u0:u1] @ P_np).T).T.astype(np.float32, copy=False)
            if eval_unmasked:
                u_r10[u0:u1], u_n10[u0:u1], u_r20[u0:u1], u_n20[u0:u1] = score_metrics_from_matrix(sub_s, tgt_sub, seen_sets[u0:u1], mask_seen=False)
            m_r10[u0:u1], m_n10[u0:u1], m_r20[u0:u1], m_n20[u0:u1] = score_metrics_from_matrix(sub_s, tgt_sub, seen_sets[u0:u1], mask_seen=True)

    free_gram(P_np, P_g, K_sp, K_dense_g)
    dt = time.time() - t0
    m_res, m_uv = pack_summary(m_r10, m_n10, m_r20, m_n20, dt)
    if eval_unmasked:
        u_res, u_uv = pack_summary(u_r10, u_n10, u_r20, u_n20, dt)
        return m_res, m_uv, u_res, u_uv
    return m_res, m_uv, None, None


def get_tale_top10_safe(
    sequences,
    num_items,
    reg,
    tau_train,
    kernel_name,
    k_param,
    beta,
    tau_inf,
    tc_te,
    pre_te,
    mask_seen=True,
    inf_mode="Train-Only",
    tau_inf_real=None,
    alpha_inf_real=None,
    actr_sp=None,
    w_actr=0.0,
    batch_u=1000,
):
    """WDDM-safe top-10 extractor for beyond-accuracy audit."""
    n_users = len(sequences)
    w_src_raw = eval_temporal_kernel(pre_te["src_dt"], tau_train, kernel_name, k_param)
    P_np, P_g, K_sp, K_dense_g = fit_tale_gram_safe(pre_te, num_items, reg, beta, w_src_raw)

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

    use_gpu = torch.cuda.is_available()
    top10_all = np.zeros((n_users, 10), dtype=np.int32)
    ndcg10_u = np.zeros(n_users, dtype=np.float64)
    for u0 in range(0, n_users, batch_u):
        u1 = min(n_users, u0 + batch_u)
        if use_gpu:
            if P_g is not None:
                Xb_g = _csr_to_torch_gpu(X_inf[u0:u1])
                XP_g = torch.sparse.mm(Xb_g, P_g)
                del Xb_g
            else:
                XP_g = torch.from_numpy((X_inf[u0:u1] @ P_np).astype(np.float32, copy=False)).to("cuda")
            sub_g = torch.mm(XP_g, K_dense_g)
            del XP_g
            if actr_sp is not None and w_actr > 0.0:
                s_a = torch.from_numpy(actr_sp[u0:u1].toarray().astype(np.float32, copy=False)).to("cuda")
                z_t = (sub_g - sub_g.mean(dim=1, keepdim=True)) / sub_g.std(dim=1, keepdim=True, unbiased=False).clamp(min=1e-8)
                z_a = (s_a - s_a.mean(dim=1, keepdim=True)) / s_a.std(dim=1, keepdim=True, unbiased=False).clamp(min=1e-8)
                sub_g = (1.0 - w_actr) * z_t + w_actr * z_a
                del s_a, z_t, z_a
            if mask_seen:
                mr, mc = [], []
                for u in range(u0, u1):
                    ss = seen_sets[u]
                    if ss:
                        mr.extend([u - u0] * len(ss))
                        mc.extend(ss)
                if mr:
                    sub_g[torch.tensor(mr, device="cuda", dtype=torch.long), torch.tensor(mc, device="cuda", dtype=torch.long)] = -1e9
            _, tk = torch.topk(sub_g, 10, dim=1)
            st = tk.cpu().numpy().astype(np.int32)
            del sub_g, tk
        else:
            sub = (K_sp.T.tocsr() @ (X_inf[u0:u1] @ P_np).T).T.astype(np.float32, copy=False)
            if mask_seen:
                for u in range(u0, u1):
                    sub[u - u0, list(seen_sets[u])] = -1e9
            ti = np.argpartition(-sub, 10, axis=1)[:, :10]
            ri = np.arange(u1 - u0)[:, None]
            st = ti[ri, np.argsort(-sub[ri, ti], axis=1)].astype(np.int32)

        top10_all[u0:u1] = st
        r10 = np.where(st == test_target[u0:u1, None])
        ndcg10_u[u0 + r10[0]] = (1.0 / np.log2(r10[1] + 2.0)) * 100.0

    free_gram(P_np, P_g, K_sp, K_dense_g)
    return top10_all, float(np.mean(ndcg10_u))


def fit_tale_components_safe(
    sequences,
    num_items,
    reg,
    tau_train,
    kernel_name,
    k_param,
    beta,
    tau_inf,
    trend_counts,
    inf_mode="Train-Only",
    tau_inf_real=None,
    alpha_inf_real=None,
    pre=None,
):
    """WDDM-safe component builder for TALE + ACT-R hybrid (returns P_or_None, P_g, K_sp, K_dense_g, X_inf, tgt, seen, time)."""
    t0 = time.time()
    n_users = len(sequences)
    if pre is None:
        pre = preextract_tale_pairs_with_pos(sequences, 50, trend_counts)
    w_src_raw = eval_temporal_kernel(pre["src_dt"], tau_train, kernel_name, k_param)
    P_np, P_g, K_sp, K_dense_g = fit_tale_gram_safe(pre, num_items, reg, beta, w_src_raw)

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
    return P_np, P_g, K_sp, K_dense_g, X_inf, test_target, seen_sets, time.time() - t0


def eval_tale_actr_hybrid_safe(P_np, P_g, K_sp, K_dense_g, X_inf, A_log_sp, test_target, seen_sets, weights, batch_u=1500):
    """WDDM-safe linear blend evaluator for TALE + ACT-R BLA."""
    n_users = X_inf.shape[0]
    res_map = {w: [np.zeros(n_users), np.zeros(n_users), np.zeros(n_users), np.zeros(n_users)] for w in weights}
    use_gpu = torch.cuda.is_available() and K_dense_g is not None
    KT_cpu = K_sp.T.tocsr() if not use_gpu else None

    for u0 in range(0, n_users, batch_u):
        u1 = min(n_users, u0 + batch_u)
        if use_gpu:
            if P_g is not None:
                Xb_g = _csr_to_torch_gpu(X_inf[u0:u1])
                XP_g = torch.sparse.mm(Xb_g, P_g)
                del Xb_g
            else:
                XP_g = torch.from_numpy((X_inf[u0:u1] @ P_np).astype(np.float32, copy=False)).to("cuda")
            s_tale = torch.mm(XP_g, K_dense_g).cpu().numpy()
            del XP_g
        else:
            s_tale = (KT_cpu @ (X_inf[u0:u1] @ P_np).T).T.astype(np.float32, copy=False)

        s_actr = A_log_sp[u0:u1].toarray().astype(np.float32, copy=False)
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

    out = {}
    for w in weights:
        out[w] = pack_summary(*res_map[w], 0.0)
    return out
