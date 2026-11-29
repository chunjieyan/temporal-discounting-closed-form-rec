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
from run_v3_part2_p03_repeat_baselines import build_actr_log1p_sparse


def get_tale_top10(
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
    batch_u=1500,
):
    """Returns top-10 item index array of shape (n_users, 10) plus NDCG@10 check."""
    n_users = len(sequences)
    w_src = eval_temporal_kernel(pre_te["src_dt"], tau_train, kernel_name, k_param)
    if abs(beta) > 1e-12:
        w_src = w_src * np.power(pre_te["src_cnt"], beta)
        w_tgt = np.power(pre_te["tgt_cnt"], beta)
    else:
        w_tgt = np.ones_like(pre_te["tgt_cnt"])

    S = sp.csr_matrix((w_src.astype(np.float32), (pre_te["src_rows"], pre_te["src_cols"])), shape=(pre_te["idx_count"], num_items), dtype=np.float32)
    T = sp.csr_matrix((w_tgt.astype(np.float32), (pre_te["tgt_rows"], pre_te["tgt_cols"])), shape=(pre_te["idx_count"], num_items), dtype=np.float32)
    G = (S.T @ S).toarray()
    G[np.arange(num_items), np.arange(num_items)] += np.float32(reg)
    K_sp = (S.T @ T).tocsr()
    del S, T

    use_gpu = torch.cuda.is_available()
    use_gpu_P = use_gpu and (num_items <= 13000)
    if use_gpu_P:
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
        P_g = None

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
    X_inf = sp.csr_matrix((np.concatenate(inf_w), (np.concatenate(inf_u), np.concatenate(inf_i))), shape=(n_users, num_items), dtype=np.float32)

    KT_g = _csr_to_torch_gpu(K_sp.T) if use_gpu else None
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
                XP_g = torch.from_numpy((X_inf[u0:u1] @ P).astype(np.float32, copy=False)).to("cuda")
            sub_g = torch.sparse.mm(KT_g, XP_g.T).T.contiguous()
            del XP_g

            if actr_sp is not None and w_actr > 0.0:
                s_a = torch.from_numpy(actr_sp[u0:u1].toarray().astype(np.float32, copy=False)).to("cuda")
                mu_t = sub_g.mean(dim=1, keepdim=True)
                sd_t = sub_g.std(dim=1, keepdim=True, unbiased=False).clamp(min=1e-8)
                z_t = (sub_g - mu_t) / sd_t
                mu_a = s_a.mean(dim=1, keepdim=True)
                sd_a = s_a.std(dim=1, keepdim=True, unbiased=False).clamp(min=1e-8)
                z_a = (s_a - mu_a) / sd_a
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
            sub = (K_sp.T.tocsr() @ (X_inf[u0:u1] @ P).T).T.astype(np.float32, copy=False)
            if mask_seen:
                for u in range(u0, u1):
                    sub[u - u0, list(seen_sets[u])] = -1e9
            ti = np.argpartition(-sub, 10, axis=1)[:, :10]
            ri = np.arange(u1 - u0)[:, None]
            st = ti[ri, np.argsort(-sub[ri, ti], axis=1)].astype(np.int32)

        top10_all[u0:u1] = st
        h10 = st == test_target[u0:u1, None]
        r10 = np.where(h10)
        ndcg10_u[u0 + r10[0]] = (1.0 / np.log2(r10[1] + 2.0)) * 100.0

    del P, P_g, KT_g, K_sp
    if use_gpu:
        torch.cuda.empty_cache()
    gc.collect()
    return top10_all, float(np.mean(ndcg10_u))


def get_actr_top10(sequences, num_items, d_actr=0.1, delta_days=1.0 / 86400.0):
    n_users = len(sequences)
    pop_cnt = np.zeros(num_items, dtype=np.float64)
    for seq in sequences:
        for _, it in seq[:-1]:
            pop_cnt[it] += 1.0
    pop_top15 = np.argsort(-pop_cnt)[:15].tolist()
    top10_all = np.zeros((n_users, 10), dtype=np.int32)
    ndcg10_u = np.zeros(n_users, dtype=np.float64)
    for u, seq in enumerate(sequences):
        tr = seq[:-1]
        tgt = seq[-1][1]
        t_last = tr[-1][0] / 86400.0
        act = {}
        for ts, it in tr:
            dt = max(0.0, t_last - ts / 86400.0) + delta_days
            act[it] = act.get(it, 0.0) + (dt ** (-d_actr))
        ranked = sorted(act.keys(), key=lambda it: (act[it], pop_cnt[it]), reverse=True)[:10]
        if len(ranked) < 10:
            s_r = set(ranked)
            for p_it in pop_top15:
                if p_it not in s_r:
                    ranked.append(p_it)
                    s_r.add(p_it)
                    if len(ranked) >= 10:
                        break
        top10_all[u] = ranked[:10]
        if tgt in ranked[:10]:
            rk = ranked[:10].index(tgt)
            ndcg10_u[u] = (1.0 / math.log2(rk + 2.0)) * 100.0
    return top10_all, float(np.mean(ndcg10_u))


def compute_beyond_accuracy(top10_all, pop_cnt, n_tr_total, num_items):
    """
    Computes 4 user-centric beyond-accuracy metrics at Top-10:
      - Cov@10 (%): unique recommended items / |I| * 100
      - LT@10 (%): percentage of recommended slots in bottom-50% catalog popularity (pop <= median(pop))
      - ARP@10: average training interaction count of recommended items (lower = less popularity bias)
      - Nov@10 (bits): mean self-information -log2(max(pop, 1) / N_tr) (higher = more individualized)
      - Gini@10: Gini inequality coefficient of item exposure across all recommended slots
    Returns (summary_dict, per_user_vecs).
    """
    med_pop = float(np.median(pop_cnt))
    is_lt = (pop_cnt <= med_pop).astype(np.float64)
    self_info = -np.log2(np.maximum(pop_cnt, 1.0) / float(n_tr_total))

    unique_items = len(np.unique(top10_all))
    cov10 = 100.0 * unique_items / float(num_items)

    lt_u = np.mean(is_lt[top10_all], axis=1) * 100.0
    arp_u = np.mean(pop_cnt[top10_all], axis=1)
    nov_u = np.mean(self_info[top10_all], axis=1)

    # Gini across entire catalog
    counts = np.bincount(top10_all.ravel(), minlength=num_items).astype(np.float64)
    counts_sorted = np.sort(counts)
    n = float(num_items)
    idx = np.arange(1, num_items + 1, dtype=np.float64)
    gini = float((np.sum((2.0 * idx - n - 1.0) * counts_sorted)) / (n * max(np.sum(counts_sorted), 1.0)))

    summary = {
        "Cov@10_pct": round(cov10, 2),
        "LT@10_pct": round(float(np.mean(lt_u)), 2),
        "ARP@10": round(float(np.mean(arp_u)), 2),
        "Nov@10_bits": round(float(np.mean(nov_u)), 3),
        "Gini@10": round(gini, 4),
        "catalog_median_pop": med_pop,
    }
    u_vecs = {"LT@10": lt_u, "ARP@10": arp_u, "Nov@10": nov_u}
    return summary, u_vecs


def main():
    ra_8k = json.load(open(os.path.join(P0_RES_DIR, "route_a_tale_8kernels_results.json"), encoding="utf-8"))
    v3_p1 = json.load(open(os.path.join(P0_RES_DIR, "v3_part1_results.json"), encoding="utf-8"))
    v3_p2_p03 = json.load(open(os.path.join(P0_RES_DIR, "v3_part2_p03_results.json"), encoding="utf-8"))
    out_path = os.path.join(P0_RES_DIR, "v3_part3_beyond_accuracy_results.json")

    ds_list = ["MovieLens-1M", "KuaiRec", "Amazon_Toys", "Amazon_Beauty", "Amazon_Sports", "Foursquare-TKY", "Gowalla"]
    all_out = {}

    for ds_name in ds_list:
        print(f"\n{'='*76}\nP2 BEYOND-ACCURACY AUDIT: {ds_name}\n{'='*76}", flush=True)
        seqs, n_u, n_i = load_dataset(ds_name)
        is_mob = ds_name in ("Foursquare-TKY", "Gowalla")
        mask_seen = not is_mob
        mode_key = "unmasked_results" if is_mob else "masked_results"

        # Training-prefix item popularity (strictly seq[:-1])
        pop_cnt = np.zeros(n_i, dtype=np.float64)
        n_tr_total = 0
        for seq in seqs:
            for _, it in seq[:-1]:
                pop_cnt[it] += 1.0
                n_tr_total += 1

        base_cfg = ra_8k[ds_name]["base_tale_cfg"]
        reg, beta, tau_inf, win_days = base_cfg["reg_weight"], base_cfg["beta"], base_cfg["tau_inf"], base_cfg["window_days"]
        tc_te = compute_causal_trend_counts(seqs, window_days=win_days)
        pre_te = preextract_tale_pairs(seqs, 50, tc_te)

        ds_res = {"mode": "Unmasked" if is_mob else "Masked", "models": {}, "stats_ML_vs_Exp": {}}
        uv_store = {}

        for kname in ["Pure_Exp", "TALE_Clipped", "Log_Decay", "ML_Exact"]:
            cfg = ra_8k[ds_name][mode_key][kname]["best_cfg"]
            top10, n10 = get_tale_top10(
                seqs, n_i, reg, cfg["tau_train"], kname, cfg["param"], beta, tau_inf, tc_te, pre_te, mask_seen=mask_seen
            )
            ba, uvs = compute_beyond_accuracy(top10, pop_cnt, n_tr_total, n_i)
            ba["NDCG@10_check"] = round(n10, 2)
            ds_res["models"][kname] = ba
            uv_store[kname] = uvs
            print(
                f"  {kname:18s} | N@10={n10:5.2f} | Cov@10={ba['Cov@10_pct']:5.2f}% | "
                f"LT@10={ba['LT@10_pct']:5.2f}% | ARP@10={ba['ARP@10']:7.2f} | Nov@10={ba['Nov@10_bits']:5.3f} | Gini={ba['Gini@10']:.4f}",
                flush=True,
            )

        if is_mob:
            # Also evaluate TALE_ML (Both), ACT-R BLA, and TALE_Both + ACT-R BLA
            both_cfg = v3_p1["p01_train_vs_inf"][ds_name]["modes"]["unmasked"]["summary"]["Both"]["ML_Exact"]["cfg"]
            top10_b, n10_b = get_tale_top10(
                seqs, n_i, reg, both_cfg["tau_train"], "ML_Exact", both_cfg["param"], beta, tau_inf, tc_te, pre_te,
                mask_seen=False, inf_mode="Both", tau_inf_real=both_cfg["tau_q"], alpha_inf_real=both_cfg["param"],
            )
            ba_b, uvs_b = compute_beyond_accuracy(top10_b, pop_cnt, n_tr_total, n_i)
            ba_b["NDCG@10_check"] = round(n10_b, 2)
            ds_res["models"]["ML_Exact_Both"] = ba_b
            uv_store["ML_Exact_Both"] = uvs_b

            d_actr = v3_p2_p03[ds_name]["repeat_baselines"]["ACT-R_BLA"]["best_d"]
            top10_a, n10_a = get_actr_top10(seqs, n_i, d_actr=d_actr)
            ba_a, uvs_a = compute_beyond_accuracy(top10_a, pop_cnt, n_tr_total, n_i)
            ba_a["NDCG@10_check"] = round(n10_a, 2)
            ds_res["models"]["ACT-R_BLA"] = ba_a
            uv_store["ACT-R_BLA"] = uvs_a

            w_hyb = v3_p2_p03[ds_name]["hybrids"]["TALE_ML_Both+ACTR"]["best_w_actr"]
            A_te = build_actr_log1p_sparse(seqs, n_i, d_actr=d_actr)
            top10_h, n10_h = get_tale_top10(
                seqs, n_i, reg, both_cfg["tau_train"], "ML_Exact", both_cfg["param"], beta, tau_inf, tc_te, pre_te,
                mask_seen=False, inf_mode="Both", tau_inf_real=both_cfg["tau_q"], alpha_inf_real=both_cfg["param"],
                actr_sp=A_te, w_actr=w_hyb,
            )
            ba_h, uvs_h = compute_beyond_accuracy(top10_h, pop_cnt, n_tr_total, n_i)
            ba_h["NDCG@10_check"] = round(n10_h, 2)
            ds_res["models"]["TALE_Both+ACTR"] = ba_h
            uv_store["TALE_Both+ACTR"] = uvs_h

            for tag in ("ML_Exact_Both", "ACT-R_BLA", "TALE_Both+ACTR"):
                ba = ds_res["models"][tag]
                print(
                    f"  {tag:18s} | N@10={ba['NDCG@10_check']:5.2f} | Cov@10={ba['Cov@10_pct']:5.2f}% | "
                    f"LT@10={ba['LT@10_pct']:5.2f}% | ARP@10={ba['ARP@10']:7.2f} | Nov@10={ba['Nov@10_bits']:5.3f} | Gini={ba['Gini@10']:.4f}",
                    flush=True,
                )

        # Paired Wilcoxon stats: ML_Exact vs Pure_Exp on LT@10, ARP@10, Nov@10
        p_raw = {}
        for met in ("LT@10", "ARP@10", "Nov@10"):
            st = paired_stat_test(uv_store["ML_Exact"][met], uv_store["Pure_Exp"][met])
            ds_res["stats_ML_vs_Exp"][met] = st
            p_raw[met] = st["p_wilcoxon"]
        ph = holm_correction(p_raw)
        for met in ds_res["stats_ML_vs_Exp"]:
            ds_res["stats_ML_vs_Exp"][met]["p_holm"] = ph[met]
        print(
            f"  [ML vs Exp Stats] dLT={ds_res['stats_ML_vs_Exp']['LT@10']['abs_diff']:+.2f}pp (pH={ph['LT@10']:.2e}) | "
            f"dARP={ds_res['stats_ML_vs_Exp']['ARP@10']['abs_diff']:+.2f} ({ds_res['stats_ML_vs_Exp']['ARP@10']['rel_diff_pct']:+.1f}%, pH={ph['ARP@10']:.2e}) | "
            f"dNov={ds_res['stats_ML_vs_Exp']['Nov@10']['abs_diff']:+.3f}b (pH={ph['Nov@10']:.2e})",
            flush=True,
        )

        all_out[ds_name] = ds_res
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_out, f, indent=2, ensure_ascii=False)

    print(f"\nSaved beyond-accuracy results to {out_path}!", flush=True)


if __name__ == "__main__":
    main()
