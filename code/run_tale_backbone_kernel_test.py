import os
import gc
import time
import json
import numpy as np
import scipy.sparse as sp
from scipy.linalg import lapack
import torch

from core import (
    P0_RES_DIR,
    DATASET_PATHS,
    FINE_TS_DATASETS,
    eval_temporal_kernel,
    load_dataset,
    build_val_sequences,
    paired_stat_test,
    holm_correction,
    _csr_to_torch_gpu,
)
from run_e1_closed_form import compute_causal_trend_counts


def run_tale_with_kernel(sequences, num_items, max_seq_len, reg_weight, tau_train, kernel_name, k_param, beta, tau_inf, trend_counts, batch_u=3000):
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

    w_src = eval_temporal_kernel(src_dt, tau_train, kernel_name, k_param)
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

    use_gpu = torch.cuda.is_available() and num_items <= 13000
    if use_gpu:
        G_t = torch.from_numpy(G).to(device="cuda", dtype=torch.float32)
        del G
        L_t = torch.linalg.cholesky(G_t)
        del G_t
        P_g = torch.cholesky_inverse(L_t)
        del L_t
        P = None
    else:
        c_f, _ = lapack.spotrf(G, lower=False, clean=False, overwrite_a=True)
        P, _ = lapack.spotri(c_f, lower=False, overwrite_c=True)
        i_lo = np.tril_indices(num_items, -1)
        P[i_lo] = P.T[i_lo]
        P_g = None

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

    KT_g = _csr_to_torch_gpu(K_sp.T) if torch.cuda.is_available() else None
    b_u = 2000 if num_items > 13000 else 3000
    for u0 in range(0, n_users, b_u):
        u1 = min(n_users, u0 + b_u)
        if torch.cuda.is_available():
            if use_gpu:
                Xb_g = _csr_to_torch_gpu(X_inf[u0:u1])
                XP_g = torch.sparse.mm(Xb_g, P_g)
                del Xb_g
            else:
                XP_g = torch.from_numpy((X_inf[u0:u1] @ P).astype(np.float32, copy=False)).to("cuda")
            sub_g = torch.sparse.mm(KT_g, XP_g.T).T.contiguous()
            del XP_g
            m_r, m_c = [], []
            for u in range(u0, u1):
                ss = seen_sets[u]
                if ss:
                    m_r.extend([u - u0] * len(ss))
                    m_c.extend(ss)
            if m_r:
                sub_g[torch.tensor(m_r, device="cuda", dtype=torch.long), torch.tensor(m_c, device="cuda", dtype=torch.long)] = -1e9
            _, topk_g = torch.topk(sub_g, 20, dim=1)
            sorted_top = topk_g.cpu().numpy()
            del sub_g, topk_g
        else:
            sub_s = (K_sp.T.tocsr() @ (X_inf[u0:u1] @ P).T).T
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

    del P, P_g, KT_g, K_sp
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return {
        "time_sec": round(time.time() - t0, 2),
        "Recall@10": round(float(np.mean(rec10_u)), 4),
        "NDCG@10": round(float(np.mean(ndcg10_u)), 4),
        "Recall@20": round(float(np.mean(rec20_u)), 4),
        "NDCG@20": round(float(np.mean(ndcg20_u)), 4),
    }, {"NDCG@10": ndcg10_u, "Recall@10": rec10_u}


def main():
    e1_cf = json.load(open(os.path.join(P0_RES_DIR, "e1_closed_form_results.json"), encoding="utf-8"))
    kernels = {
        "Pure_Exp":        [None],
        "TALE_Clipped":    [0.05, 0.20, 0.40],
        "Simple_PowerLaw": [0.35, 0.65, 1.00],
        "Stretched_Exp":   [0.30, 0.55, 0.80],
        "Log_Decay":       [0.50, 1.00, 2.00],
        "ML_Exact":        [0.30, 0.55, 0.80],
    }
    out = {}
    for ds_name in ("MovieLens-1M", "KuaiRec", "Amazon_Toys", "Amazon_Beauty"):
        print("\n" + "=" * 72)
        print(f"OFFICIAL TALE BACKBONE x KERNEL REPLACEMENT: {ds_name}")
        print("=" * 72, flush=True)
        seqs, n_u, n_i = load_dataset(ds_name)
        val_seqs = build_val_sequences(seqs)
        cfg = e1_cf[ds_name]["TALE_Official"]["best_cfg"]
        reg, beta, tau_inf, win_days = cfg["reg_weight"], cfg["beta"], cfg["tau_inf"], cfg["window_days"]
        is_fine = ds_name in FINE_TS_DATASETS
        tau_cands = [cfg["tau_train"], cfg["tau_train"] * 5.0] if is_fine else [0.5, 10.0, 100.0]

        tc_val = compute_causal_trend_counts(val_seqs, window_days=win_days)
        tc_te = compute_causal_trend_counts(seqs, window_days=win_days)

        ds_res = {}
        ds_uv = {}
        for kn, pars in kernels.items():
            best_v, best_c = -1.0, None
            for tt in tau_cands:
                for p in pars:
                    mv, _ = run_tale_with_kernel(val_seqs, n_i, 50, reg, tt, kn, p, beta, tau_inf, tc_val)
                    if mv["NDCG@10"] > best_v:
                        best_v, best_c = mv["NDCG@10"], (tt, p)
            mt, uvt = run_tale_with_kernel(seqs, n_i, 50, reg, best_c[0], kn, best_c[1], beta, tau_inf, tc_te)
            mt["best_cfg"] = {"tau_train": best_c[0], "param": best_c[1]}
            ds_res[kn] = mt
            ds_uv[kn] = uvt
            print(f"  TALE+{kn:15s} | R@10={mt['Recall@10']:6.3f} | N@10={mt['NDCG@10']:6.3f} | cfg={best_c}", flush=True)

        stats = {}
        p_raw = {}
        for kn in kernels:
            if kn == "ML_Exact":
                continue
            r = paired_stat_test(ds_uv["ML_Exact"]["NDCG@10"], ds_uv[kn]["NDCG@10"])
            stats[kn] = r
            p_raw[kn] = r["p_wilcoxon"]
        p_h = holm_correction(p_raw)
        for kn in stats:
            stats[kn]["p_holm"] = p_h[kn]
        for kn in ("Pure_Exp", "TALE_Clipped", "Simple_PowerLaw", "Stretched_Exp", "Log_Decay"):
            s = stats[kn]
            print(f"    ML_Exact vs {kn:15s}: diff={s['abs_diff']:+.4f} | p_W={s['p_wilcoxon']:.2e} | p_Holm={s['p_holm']:.2e}", flush=True)
        out[ds_name] = {"results": ds_res, "stats_ML_vs_rivals": stats}

    out_path = os.path.join(P0_RES_DIR, "tale_backbone_kernel_test.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {out_path}!", flush=True)


if __name__ == "__main__":
    main()
