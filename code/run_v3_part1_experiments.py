"""
V3 Archived Reference - Part 1 (P0-1 + P1-2) Complete Experiments:
  1) P0-1: Decoupling Training-Side vs. Inference-Side Real-Time Temporal Kernels
     - All 7 datasets (Masked on all 7; Unmasked on KuaiRec, Foursquare-TKY, Gowalla)
     - 4 kernels: Pure_Exp, TALE_Clipped, ML_Exact, Log_Decay
     - 3 regimes: Train-Only (positional inf), Inference-Only (positional train + real-time inf),
       Both (real-time train + real-time inf), strictly zero target-timestamp (t_now) leakage
     - Paired Wilcoxon signed-rank tests with Holm-Bonferroni correction + 2000-bootstrap 95% CI
  2) P1-2: User-Level Individual Heterogeneity & Foursquare-TKY Venue-Category Verification
     - Part A: Per-quartile optimal (tau, alpha) across user median-gap & activity quartiles
     - Part B: Individual user gap-tail heaviness vs. per-user (ML_Exact - Pure_Exp) NDCG@10 gain
       (Spearman rho, p-value, 2000-bootstrap 95% CI)
     - Part C: Foursquare-TKY ground-truth venue category breakdown from dataset_tsmc2014.zip
"""
import os
import gc
import time
import json
import zipfile
from collections import Counter
import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr, wilcoxon
import torch

from core import (
    P0_DIR,
    P0_RES_DIR,
    ALL_DATASET_PATHS,
    FINE_TS_DATASETS,
    eval_temporal_kernel,
    load_dataset,
    build_val_sequences,
    paired_stat_test,
    holm_correction,
    _csr_to_torch_gpu,
)
from run_e1_closed_form import compute_causal_trend_counts
from run_a2_tale_kernels_complete import hybrid_gpu_chol_cpu_inv, preextract_tale_pairs

OUT_JSON = os.path.join(P0_RES_DIR, "v3_part1_results.json")
TALE_RES_JSON = os.path.join(P0_RES_DIR, "route_a_tale_8kernels_results.json")
FSQ_ZIP = os.path.join(P0_DIR, "datasets", "dataset_tsmc2014.zip")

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
KERNELS_P01 = ["Pure_Exp", "TALE_Clipped", "ML_Exact", "Log_Decay"]


def get_param_grid(kernel_name):
    if kernel_name == "Pure_Exp":
        return [None]
    elif kernel_name == "TALE_Clipped":
        return [0.05, 0.20, 0.40]
    elif kernel_name == "ML_Exact":
        return [0.30, 0.55, 0.80]
    elif kernel_name == "Log_Decay":
        return [0.50, 1.00, 2.00]
    raise ValueError(kernel_name)


def get_tau_grid(ds_name, tau0, kernel_name):
    if ds_name == "MovieLens-1M":
        taus = [tau0, 5.0 * tau0, 0.05]
        if kernel_name == "Pure_Exp":
            taus.append(50.0)
    elif ds_name in FINE_TS_DATASETS:
        taus = [max(tau0, 0.05), 0.5, 2.5]
        if kernel_name == "Pure_Exp":
            taus.append(50.0)
    else:
        taus = [0.5, 10.0, 100.0]
        if kernel_name == "Pure_Exp":
            taus.append(300.0)
    # Deduplicate preserving order
    out = []
    for t in taus:
        if all(abs(t - x) > 1e-12 for x in out):
            out.append(float(t))
    return out


def get_inf_tau_grid(ds_name, tau0, tau_train=None):
    if ds_name == "MovieLens-1M":
        cands = [tau0, 5.0 * tau0, 0.05, 0.5, 5.0, 50.0]
    elif ds_name in FINE_TS_DATASETS:
        cands = [tau0, max(tau0, 0.05), 0.5, 2.5, 14.0, 50.0]
    else:
        cands = [0.5, 5.0, 10.0, 50.0, 100.0, 300.0]
    if tau_train is not None:
        cands.append(float(tau_train))
    out = []
    for t in sorted(cands):
        if t > 0 and all(abs(t - x) / max(t, 1e-12) > 1e-3 for x in out):
            out.append(float(t))
    return out


def preextract_tale_pairs_with_pos(sequences, max_seq_len, trend_counts):
    """Same as preextract_tale_pairs plus discrete step-distance src_pos = (j+1 - k)."""
    src_rows, src_cols, src_dt, src_pos, src_cnt = [], [], [], [], []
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
            src_pos.append(np.arange(n_src, 0, -1, dtype=np.float64))
            src_cnt.append(cnts[:n_src])
            tgt_rows.append(idx_count)
            tgt_cols.append(its[j + 1])
            tgt_cnt.append(cnts[j + 1])
            idx_count += 1
    return {
        "src_rows": np.concatenate(src_rows),
        "src_cols": np.concatenate(src_cols),
        "src_dt": np.concatenate(src_dt),
        "src_pos": np.concatenate(src_pos),
        "src_cnt": np.concatenate(src_cnt),
        "tgt_rows": np.asarray(tgt_rows, dtype=np.int32),
        "tgt_cols": np.asarray(tgt_cols, dtype=np.int32),
        "tgt_cnt": np.asarray(tgt_cnt, dtype=np.float64),
        "idx_count": idx_count,
    }


def fit_tale_gram(pre, num_items, reg_weight, beta, w_src_raw):
    """Compute exact P = (S^T S + lam I)^{-1} and K = S^T T once; keep on GPU if fits."""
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

    use_full_gpu_inv = torch.cuda.is_available() and num_items <= 13000
    use_gpu_eval = torch.cuda.is_available() and num_items <= 22000
    if use_full_gpu_inv:
        G_t = torch.from_numpy(G).to(device="cuda", dtype=torch.float32)
        del G
        L_t = torch.linalg.cholesky(G_t)
        del G_t
        P_g = torch.cholesky_inverse(L_t)
        del L_t
        P_np = None
    else:
        P_np = hybrid_gpu_chol_cpu_inv(G)
        del G
        if use_gpu_eval:
            P_g = torch.from_numpy(P_np).to(device="cuda", dtype=torch.float32)
            del P_np
            P_np = None
        else:
            P_g = None

    KT_g = _csr_to_torch_gpu(K_sp.T) if torch.cuda.is_available() else None
    return P_np, P_g, K_sp, KT_g


def free_gram(P_np, P_g, K_sp, KT_g):
    del P_np, P_g, K_sp, KT_g
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def preextract_inf_data(sequences, max_seq_len):
    """Pre-extract flat inference query arrays once per split for 500x faster vectorized kernel evaluation."""
    n_users = len(sequences)
    inf_u, inf_i, inf_pos, inf_dt = [], [], [], []
    test_target = np.zeros(n_users, dtype=np.int32)
    seen_sets = []
    for u, seq in enumerate(sequences):
        tr = seq[:-1]
        test_target[u] = seq[-1][1]
        seen_sets.append(set(x[1] for x in tr))
        if len(tr) > max_seq_len:
            tr = tr[-max_seq_len:]
        m = len(tr)
        ts_tr = np.array([x[0] for x in tr], dtype=np.float64) / 86400.0
        inf_u.append(np.full(m, u, dtype=np.int32))
        inf_i.append(np.array([x[1] for x in tr], dtype=np.int32))
        inf_pos.append(np.arange(m - 1, -1, -1, dtype=np.float64))
        inf_dt.append(np.maximum(0.0, ts_tr[-1] - ts_tr))
    return {
        "n_users": n_users,
        "inf_u": np.concatenate(inf_u),
        "inf_i": np.concatenate(inf_i),
        "inf_pos": np.concatenate(inf_pos),
        "inf_dt": np.concatenate(inf_dt),
        "test_target": test_target,
        "seen_sets": seen_sets,
    }


def build_X_inf_fast(inf_pre, num_items, inf_mode, tau_inf, kernel_name=None, k_param=None):
    """Vectorized strictly leakage-free inference query matrix builder."""
    if inf_mode == "positional":
        w = np.exp(-inf_pre["inf_pos"] / max(float(tau_inf), 1e-9))
    elif inf_mode == "realtime":
        w = eval_temporal_kernel(inf_pre["inf_dt"], tau_inf, kernel_name, k_param)
    else:
        raise ValueError(inf_mode)
    X_inf = sp.csr_matrix(
        (w.astype(np.float32), (inf_pre["inf_u"], inf_pre["inf_i"])),
        shape=(inf_pre["n_users"], num_items),
        dtype=np.float32,
    )
    return X_inf, inf_pre["test_target"], inf_pre["seen_sets"]


def eval_with_gram(P_np, P_g, K_sp, KT_g, X_inf, test_target, seen_sets, num_items, eval_unmasked=False):
    n_users = X_inf.shape[0]
    m_r10 = np.zeros(n_users, dtype=np.float64)
    m_n10 = np.zeros(n_users, dtype=np.float64)
    u_r10 = np.zeros(n_users, dtype=np.float64) if eval_unmasked else None
    u_n10 = np.zeros(n_users, dtype=np.float64) if eval_unmasked else None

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
                XP_g = torch.from_numpy((X_inf[u0:u1] @ P_np).astype(np.float32, copy=False)).to("cuda")
            sub_g = torch.sparse.mm(KT_g, XP_g.T).T.contiguous()
            del XP_g
            if eval_unmasked:
                _, topk_u = torch.topk(sub_g, 10, dim=1)
                st_u = topk_u.cpu().numpy()
                del topk_u
                h10 = st_u == tgt_sub
                u_r10[u0:u1] = np.any(h10, axis=1).astype(np.float64) * 100.0
                r10 = np.where(h10)
                u_n10[u0 + r10[0]] = (1.0 / np.log2(r10[1] + 2.0)) * 100.0

            mr, mc = [], []
            for u in range(u0, u1):
                ss = seen_sets[u]
                if ss:
                    mr.extend([u - u0] * len(ss))
                    mc.extend(ss)
            if mr:
                sub_g[
                    torch.tensor(mr, device="cuda", dtype=torch.long),
                    torch.tensor(mc, device="cuda", dtype=torch.long),
                ] = -1e9
            _, topk_m = torch.topk(sub_g, 10, dim=1)
            st_m = topk_m.cpu().numpy()
            del sub_g, topk_m
        else:
            sub_s = (K_sp.T.tocsr() @ (X_inf[u0:u1] @ P_np).T).T.astype(np.float32, copy=False)
            if eval_unmasked:
                ti = np.argpartition(-sub_s, 10, axis=1)[:, :10]
                ri = np.arange(u1 - u0)[:, None]
                st_u = ti[ri, np.argsort(-sub_s[ri, ti], axis=1)]
                h10 = st_u == tgt_sub
                u_r10[u0:u1] = np.any(h10, axis=1).astype(np.float64) * 100.0
                r10 = np.where(h10)
                u_n10[u0 + r10[0]] = (1.0 / np.log2(r10[1] + 2.0)) * 100.0
            for u in range(u0, u1):
                sub_s[u - u0, list(seen_sets[u])] = -1e9
            ti = np.argpartition(-sub_s, 10, axis=1)[:, :10]
            ri = np.arange(u1 - u0)[:, None]
            st_m = ti[ri, np.argsort(-sub_s[ri, ti], axis=1)]

        h10 = st_m == tgt_sub
        m_r10[u0:u1] = np.any(h10, axis=1).astype(np.float64) * 100.0
        r10 = np.where(h10)
        m_n10[u0 + r10[0]] = (1.0 / np.log2(r10[1] + 2.0)) * 100.0

    return (m_n10, m_r10), (u_n10, u_r10)


def bootstrap_spearman(x, y, n_boot=2000, seed=42):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    rho, pval = spearmanr(x, y)
    rng = np.random.default_rng(seed)
    # Fast vectorized bootstrap on rank-transformed data (Spearman = Pearson of ranks)
    from scipy.stats import rankdata
    boots = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb = rankdata(x[idx])
        yb = rankdata(y[idx])
        xb -= xb.mean()
        yb -= yb.mean()
        denom = np.sqrt(np.sum(xb * xb) * np.sum(yb * yb))
        boots[b] = np.sum(xb * yb) / denom if denom > 0 else 0.0
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "n": int(n),
        "spearman_rho": round(float(rho), 5),
        "p_value": float(pval),
        "ci95_low": round(float(lo), 5),
        "ci95_high": round(float(hi), 5),
    }


def compute_user_temporal_stats(sequences):
    """Compute per-user training-prefix temporal statistics (zero leakage)."""
    n_u = len(sequences)
    med_gap = np.full(n_u, np.nan)
    tail_ratio = np.full(n_u, np.nan)
    hill_xi = np.full(n_u, np.nan)
    cv_gap = np.full(n_u, np.nan)
    hist_len = np.zeros(n_u, dtype=np.int32)
    n_pos_gaps = np.zeros(n_u, dtype=np.int32)

    for u, seq in enumerate(sequences):
        tr = seq[:-1]
        hist_len[u] = len(tr)
        ts = np.array([x[0] for x in tr], dtype=np.float64) / 86400.0
        gaps = np.diff(ts)
        pos = gaps[gaps > 0.0]
        n_pos_gaps[u] = len(pos)
        if len(pos) >= 1:
            med_gap[u] = float(np.median(pos))
        if len(pos) >= 2:
            p50 = float(np.median(pos))
            p90 = float(np.percentile(pos, 90))
            if p50 > 0:
                tail_ratio[u] = float(np.log10(max(p90 / p50, 1.0)))
            mu = float(np.mean(pos))
            if mu > 0:
                cv_gap[u] = float(np.std(pos) / mu)
        if len(pos) >= 4:
            sp_desc = np.sort(pos)[::-1]
            k = max(2, int(0.25 * len(sp_desc)))
            if k < len(sp_desc) and sp_desc[k] > 0:
                hill_xi[u] = float(np.mean(np.log(sp_desc[:k] / sp_desc[k])))
    return {
        "med_gap": med_gap,
        "tail_ratio": tail_ratio,
        "hill_xi": hill_xi,
        "cv_gap": cv_gap,
        "hist_len": hist_len,
        "n_pos_gaps": n_pos_gaps,
    }


def assign_quartiles(values):
    """Assign each user to quartile 0..3 handling ties cleanly via rank quantiles."""
    n = len(values)
    # Replace NaN (all-tie users with 0 positive gaps) with -1 so they go to Q1 (fastest/zero-gap)
    v = np.where(np.isnan(values), -1.0, values)
    order = np.argsort(v, kind="mergesort")
    q = np.zeros(n, dtype=np.int32)
    for rank, idx in enumerate(order):
        q[idx] = min(3, (4 * rank) // n)
    return q


def map_fsq_macro_category(raw_cat):
    """Deterministic, transparent mapping of Foursquare-TKY raw categories into 6 macro-categories."""
    c = raw_cat.lower()
    # 1. Transit & Commute
    transit_kw = [
        "train", "subway", "bus ", "bus station", "light rail", "ferry", "airport",
        "road", "bridge", "parking", "taxi", "toll", "platform", "travel", "metro",
        "tram", "station", "highway", "rest area", "gas station", "moving target", "pier", "harbor"
    ]
    if any(k in c for k in transit_kw):
        return "Transit & Commute"
    # 2. Work, Campus & Home
    work_home_kw = [
        "home (private)", "residential", "housing", "neighborhood", "apartment",
        "office", "college", "university", "school", "student", "government",
        "building", "coworking", "factory", "medical", "hospital", "doctor",
        "dentist", "clinic", "library", "embassy", "courthouse", "post office",
        "bank", "military", "tech startup", "conference", "convention", "police", "fire station"
    ]
    if any(k in c for k in work_home_kw):
        return "Work, Campus & Home"
    # 3. Dining, Cafes & Bars
    dining_kw = [
        "restaurant", "ramen", "noodle", "café", "cafe", "coffee", "bar", "bakery",
        "pub", "sake", "diner", "sushi", "fast food", "tea room", "dessert", "pizza",
        "steakhouse", "izakaya", "bistro", "brewery", "bbq", "burger", "donut",
        "ice cream", "sandwich", "snack", "food truck", "food court", "breakfast",
        "dumpling", "fried chicken", "curry", "deli", "bodega", "cupcake", "gastropub",
        "beer", "wine", "cocktail", "karaoke", "nightclub", "lounge", "wings", "taco", "soup", "salad", "bagel"
    ]
    if any(k in c for k in dining_kw):
        return "Dining, Cafes & Bars"
    # 4. Local Retail & Shopping
    shop_kw = [
        "shop", "store", "mall", "market", "supermarket", "bookstore", "boutique",
        "clothing", "cosmetics", "pharmacy", "drugstore", "department", "electronics",
        "convenience", "hardware", "furniture", "jewelry", "shoe", "gift", "toy",
        "flower", "pet", "salon", "barbershop", "laundry", "dry cleaner", "retail",
        "automotive", "bike", "camera", "music store", "record", "video game", "optical", "paper", "thrift", "flea"
    ]
    if any(k in c for k in shop_kw):
        return "Local Retail & Shopping"
    # 5. Fitness, Leisure & Culture
    leisure_kw = [
        "gym", "fitness", "park", "arcade", "movie", "theater", "theatre", "music venue",
        "museum", "stadium", "shrine", "temple", "church", "event space", "spa", "pool",
        "playground", "zoo", "garden", "art", "bowling", "concert", "aquarium", "beach",
        "campground", "casino", "comedy", "golf", "historic", "hot spring", "monument",
        "outdoors", "plaza", "recreation", "scenic", "ski", "soccer", "baseball",
        "basketball", "tennis", "track", "theme park", "water park", "general entertainment",
        "performing arts", "gallery", "civic", "cemetery", "river", "lake", "mountain"
    ]
    if any(k in c for k in leisure_kw):
        return "Fitness, Leisure & Culture"
    # 6. Hotels & Other
    return "Hotels & Other"


def load_fsq_item_categories():
    """Map integer item_id from load_dataset('Foursquare-TKY') -> raw venue category."""
    vid2cat = {}
    with zipfile.ZipFile(FSQ_ZIP) as zf:
        for line in zf.read("dataset_tsmc2014/dataset_TSMC2014_TKY.txt").decode("latin-1").splitlines():
            parts = line.split("\t")
            if len(parts) >= 4:
                vid2cat[parts[1]] = parts[3]

    # Reconstruct exact item_map from load_dataset("Foursquare-TKY")
    csv_path = ALL_DATASET_PATHS["Foursquare-TKY"]
    item_map = {}
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        header = [h.strip().strip('"') for h in f.readline().strip().split(",")]
        i_idx = header.index("item_id")
        for line in f:
            parts = line.strip().split(",")
            if len(parts) <= i_idx:
                continue
            i_raw = parts[i_idx]
            if i_raw not in item_map:
                item_map[i_raw] = len(item_map)
    idx2cat = {idx: vid2cat.get(raw_id, "UNKNOWN") for raw_id, idx in item_map.items()}
    return idx2cat


def run_all():
    t_global = time.time()
    tale_saved = json.load(open(TALE_RES_JSON, encoding="utf-8"))
    results = {
        "p01_train_vs_inf": {},
        "p12_user_heterogeneity": {},
        "p12_fsq_venue_categories": {},
    }

    for ds in DATASETS:
        t_ds = time.time()
        print(f"\n================ {ds} ================", flush=True)
        seqs, n_users, n_items = load_dataset(ds)
        val_seqs = build_val_sequences(seqs)
        base_cfg = tale_saved[ds]["base_tale_cfg"]
        reg_w = float(base_cfg["reg_weight"])
        beta = float(base_cfg["beta"])
        tau_inf_pos = float(base_cfg["tau_inf"])
        win_days = float(base_cfg["window_days"])
        tau0 = float(base_cfg["tau0"])
        eval_unm = ds in UNMASKED_DS
        max_len = 50

        tc_test = compute_causal_trend_counts(seqs, win_days)
        tc_val = compute_causal_trend_counts(val_seqs, win_days)
        pre_test = preextract_tale_pairs_with_pos(seqs, max_len, tc_test)
        pre_val = preextract_tale_pairs_with_pos(val_seqs, max_len, tc_val)
        inf_pre_test = preextract_inf_data(seqs, max_len)
        inf_pre_val = preextract_inf_data(val_seqs, max_len)

        ds_p01 = {"modes": {}}
        modes_list = ["masked", "unmasked"] if eval_unm else ["masked"]

        # ------------------------------------------------------------------
        # P0-1A: Inference-Only regime (ONE positional training Gram inversion!)
        # ------------------------------------------------------------------
        w_pos_val = np.exp(-(pre_val["src_pos"] - 1.0) / max(tau_inf_pos, 1e-9))
        P_v_np, P_v_g, K_v, KT_v = fit_tale_gram(pre_val, n_items, reg_w, beta, w_pos_val)

        inf_only_best = {m: {} for m in modes_list}
        for kname in KERNELS_P01:
            pgrid = get_param_grid(kname)
            tgrid = get_inf_tau_grid(ds, tau0)
            best_score = {m: -1.0 for m in modes_list}
            for param in pgrid:
                for tq in tgrid:
                    X_v, tgt_v, seen_v = build_X_inf_fast(inf_pre_val, n_items, "realtime", tq, kname, param)
                    (mn10, _), (un10, _) = eval_with_gram(P_v_np, P_v_g, K_v, KT_v, X_v, tgt_v, seen_v, n_items, eval_unm)
                    sc_m = float(np.mean(mn10))
                    if sc_m > best_score["masked"]:
                        best_score["masked"] = sc_m
                        inf_only_best["masked"][kname] = {"tau_q": tq, "param": param, "val_ndcg10": round(sc_m, 4)}
                    if eval_unm:
                        sc_u = float(np.mean(un10))
                        if sc_u > best_score["unmasked"]:
                            best_score["unmasked"] = sc_u
                            inf_only_best["unmasked"][kname] = {"tau_q": tq, "param": param, "val_ndcg10": round(sc_u, 4)}
        free_gram(P_v_np, P_v_g, K_v, KT_v)

        w_pos_test = np.exp(-(pre_test["src_pos"] - 1.0) / max(tau_inf_pos, 1e-9))
        P_t_np, P_t_g, K_t, KT_t = fit_tale_gram(pre_test, n_items, reg_w, beta, w_pos_test)

        per_user_scores = {m: {"Train-Only": {}, "Inference-Only": {}, "Both": {}} for m in modes_list}
        summary_scores = {m: {"Train-Only": {}, "Inference-Only": {}, "Both": {}} for m in modes_list}

        for kname in KERNELS_P01:
            for mode in modes_list:
                cfg = inf_only_best[mode][kname]
                X_t, tgt_t, seen_t = build_X_inf_fast(inf_pre_test, n_items, "realtime", cfg["tau_q"], kname, cfg["param"])
                (mn10, mr10), (un10, ur10) = eval_with_gram(
                    P_t_np, P_t_g, K_t, KT_t, X_t, tgt_t, seen_t, n_items, eval_unmasked=(mode == "unmasked")
                )
                n10 = un10 if mode == "unmasked" else mn10
                r10 = ur10 if mode == "unmasked" else mr10
                per_user_scores[mode]["Inference-Only"][kname] = n10
                summary_scores[mode]["Inference-Only"][kname] = {
                    "NDCG@10": round(float(np.mean(n10)), 4),
                    "Recall@10": round(float(np.mean(r10)), 4),
                    "cfg": cfg,
                }
        free_gram(P_t_np, P_t_g, K_t, KT_t)
        print(f"  [{ds}] Inference-Only done ({time.time()-t_ds:.1f}s)", flush=True)

        # ------------------------------------------------------------------
        # P0-1B: Train-Only & Both regimes (4 kernels, reusing Table 6 optimal training cfg!)
        # ------------------------------------------------------------------
        mode_k_tr_cfgs = {}
        unique_tr_jobs = {}
        for mode in modes_list:
            src_dict = tale_saved[ds]["unmasked_results" if mode == "unmasked" else "masked_results"]
            for kname in KERNELS_P01:
                c = src_dict[kname]["best_cfg"]
                key = (kname, float(c["tau_train"]), None if c["param"] is None else float(c["param"]))
                mode_k_tr_cfgs[(mode, kname)] = key
                unique_tr_jobs.setdefault(key, []).append(mode)

        X_pos_test, tgt_pos_t, seen_pos_t = build_X_inf_fast(inf_pre_test, n_items, "positional", tau_inf_pos)
        X_pos_val, tgt_pos_v, seen_pos_v = build_X_inf_fast(inf_pre_val, n_items, "positional", tau_inf_pos)

        for (kname, tau_tr, param), job_modes in unique_tr_jobs.items():
            need_unm = "unmasked" in job_modes
            # 1) Select best inference tau_q on validation for 'Both'
            w_val_k = eval_temporal_kernel(pre_val["src_dt"], tau_tr, kname, param)
            P_v_np, P_v_g, K_v, KT_v = fit_tale_gram(pre_val, n_items, reg_w, beta, w_val_k)
            inf_grid = get_inf_tau_grid(ds, tau0, tau_tr)
            best_both_cfg = {}
            best_both_val = {m: -1.0 for m in job_modes}
            for tq in inf_grid:
                X_v, tgt_v, seen_v = build_X_inf_fast(inf_pre_val, n_items, "realtime", tq, kname, param)
                (mn10, _), (un10, _) = eval_with_gram(P_v_np, P_v_g, K_v, KT_v, X_v, tgt_v, seen_v, n_items, need_unm)
                if "masked" in job_modes:
                    sc = float(np.mean(mn10))
                    if sc > best_both_val["masked"]:
                        best_both_val["masked"] = sc
                        best_both_cfg["masked"] = {"tau_train": tau_tr, "tau_q": tq, "param": param, "val_ndcg10": round(sc, 4)}
                if "unmasked" in job_modes:
                    sc = float(np.mean(un10))
                    if sc > best_both_val["unmasked"]:
                        best_both_val["unmasked"] = sc
                        best_both_cfg["unmasked"] = {"tau_train": tau_tr, "tau_q": tq, "param": param, "val_ndcg10": round(sc, 4)}
            free_gram(P_v_np, P_v_g, K_v, KT_v)

            # 2) Single test Gram inversion -> evaluate BOTH Train-Only (positional) AND Both (real-time inf)
            w_test_k = eval_temporal_kernel(pre_test["src_dt"], tau_tr, kname, param)
            P_t_np, P_t_g, K_t, KT_t = fit_tale_gram(pre_test, n_items, reg_w, beta, w_test_k)

            # Train-Only (exact positional inference)
            (mn10_p, mr10_p), (un10_p, ur10_p) = eval_with_gram(
                P_t_np, P_t_g, K_t, KT_t, X_pos_test, tgt_pos_t, seen_pos_t, n_items, need_unm
            )
            for mode in job_modes:
                n10 = un10_p if mode == "unmasked" else mn10_p
                r10 = ur10_p if mode == "unmasked" else mr10_p
                per_user_scores[mode]["Train-Only"][kname] = n10
                summary_scores[mode]["Train-Only"][kname] = {
                    "NDCG@10": round(float(np.mean(n10)), 4),
                    "Recall@10": round(float(np.mean(r10)), 4),
                    "cfg": {"tau_train": tau_tr, "tau_inf_pos": tau_inf_pos, "param": param},
                }

            # Both (real-time kernel at inference with selected tau_q)
            for mode in job_modes:
                bcfg = best_both_cfg[mode]
                X_rt, tgt_t, seen_t = build_X_inf_fast(inf_pre_test, n_items, "realtime", bcfg["tau_q"], kname, param)
                (mn10_b, mr10_b), (un10_b, ur10_b) = eval_with_gram(
                    P_t_np, P_t_g, K_t, KT_t, X_rt, tgt_t, seen_t, n_items, eval_unmasked=(mode == "unmasked")
                )
                n10 = un10_b if mode == "unmasked" else mn10_b
                r10 = ur10_b if mode == "unmasked" else mr10_b
                per_user_scores[mode]["Both"][kname] = n10
                summary_scores[mode]["Both"][kname] = {
                    "NDCG@10": round(float(np.mean(n10)), 4),
                    "Recall@10": round(float(np.mean(r10)), 4),
                    "cfg": bcfg,
                }
            free_gram(P_t_np, P_t_g, K_t, KT_t)

        # Statistical tests for P0-1 (Holm-corrected Wilcoxon + 2000 bootstrap CI)
        for mode in modes_list:
            stats_regime = {}
            for cmp_reg in ("Both", "Inference-Only"):
                raw_tests = {}
                pvals = {}
                for kname in KERNELS_P01:
                    st = paired_stat_test(per_user_scores[mode][cmp_reg][kname], per_user_scores[mode]["Train-Only"][kname])
                    raw_tests[kname] = st
                    pvals[kname] = st["p_wilcoxon"]
                p_holm = holm_correction(pvals)
                for kname in KERNELS_P01:
                    raw_tests[kname]["p_holm"] = p_holm[kname]
                stats_regime[f"{cmp_reg}_vs_Train-Only"] = raw_tests

            for reg in ("Inference-Only", "Both", "Train-Only"):
                raw_tests = {}
                pvals = {}
                for rival in ("Pure_Exp", "TALE_Clipped", "Log_Decay"):
                    st = paired_stat_test(per_user_scores[mode][reg]["ML_Exact"], per_user_scores[mode][reg][rival])
                    raw_tests[rival] = st
                    pvals[rival] = st["p_wilcoxon"]
                p_holm = holm_correction(pvals)
                for rival in ("Pure_Exp", "TALE_Clipped", "Log_Decay"):
                    raw_tests[rival]["p_holm"] = p_holm[rival]
                stats_regime[f"ML_vs_rivals_in_{reg}"] = raw_tests

            ds_p01["modes"][mode] = {
                "summary": summary_scores[mode],
                "stats": stats_regime,
            }
            print(f"  [{ds} | {mode}]", flush=True)
            for reg in ("Train-Only", "Inference-Only", "Both"):
                row = " | ".join(f"{k}:{summary_scores[mode][reg][k]['NDCG@10']:.3f}" for k in KERNELS_P01)
                print(f"    {reg:14s}: {row}", flush=True)

        results["p01_train_vs_inf"][ds] = ds_p01

        # ------------------------------------------------------------------
        # P1-2: User-Level Individual Heterogeneity (Primary mode per dataset)
        # ------------------------------------------------------------------
        prim_mode = "unmasked" if ds in ("Foursquare-TKY", "Gowalla") else "masked"
        prim_unm = prim_mode == "unmasked"
        t_p12 = time.time()

        ustats_test = compute_user_temporal_stats(seqs)
        gain_train_only = per_user_scores[prim_mode]["Train-Only"]["ML_Exact"] - per_user_scores[prim_mode]["Train-Only"]["Pure_Exp"]
        gain_both = per_user_scores[prim_mode]["Both"]["ML_Exact"] - per_user_scores[prim_mode]["Both"]["Pure_Exp"]

        spearman_res = {}
        for gname, gvec in [("Train-Only", gain_train_only), ("Both", gain_both)]:
            spearman_res[gname] = {}
            for feat_name, fvec in [
                ("hill_xi", ustats_test["hill_xi"]),
                ("tail_ratio_log10", ustats_test["tail_ratio"]),
                ("cv_gap", ustats_test["cv_gap"]),
                ("median_gap_log10", np.where(ustats_test["med_gap"] > 0, np.log10(np.maximum(ustats_test["med_gap"], 1e-12)), np.nan)),
                ("hist_len", ustats_test["hist_len"].astype(np.float64)),
            ]:
                mask = ~np.isnan(fvec)
                if int(np.sum(mask)) >= 30 and np.std(fvec[mask]) > 0:
                    spearman_res[gname][feat_name] = bootstrap_spearman(fvec[mask], gvec[mask], n_boot=2000, seed=42)

        # Part A: 4-Quartile Per-Group Optimal (tau, alpha) on ML_Exact (zero leakage!)
        ustats_val = compute_user_temporal_stats(val_seqs)
        q_gap_val = assign_quartiles(ustats_val["med_gap"])
        q_gap_test = assign_quartiles(ustats_test["med_gap"])
        q_len_val = assign_quartiles(ustats_val["hist_len"].astype(np.float64))
        q_len_test = assign_quartiles(ustats_test["hist_len"].astype(np.float64))

        ml_taus = get_tau_grid(ds, tau0, "ML_Exact")
        ml_alphas = get_param_grid("ML_Exact")
        ml_cfgs = [(t, a) for t in ml_taus for a in ml_alphas]

        val_mat = np.zeros((len(ml_cfgs), len(val_seqs)), dtype=np.float64)
        for ci, (t_c, a_c) in enumerate(ml_cfgs):
            wv = eval_temporal_kernel(pre_val["src_dt"], t_c, "ML_Exact", a_c)
            Pv_np, Pv_g, Kv, KTv = fit_tale_gram(pre_val, n_items, reg_w, beta, wv)
            (mn10, _), (un10, _) = eval_with_gram(Pv_np, Pv_g, Kv, KTv, X_pos_val, tgt_pos_v, seen_pos_v, n_items, prim_unm)
            val_mat[ci] = un10 if prim_unm else mn10
            free_gram(Pv_np, Pv_g, Kv, KTv)

        def summarize_quartiles(q_val, q_test, raw_val_test_feat):
            q_info = []
            chosen_cfgs = set()
            for qid in range(4):
                vmask = q_val == qid
                means = np.mean(val_mat[:, vmask], axis=1)
                best_ci = int(np.argmax(means))
                t_b, a_b = ml_cfgs[best_ci]
                chosen_cfgs.add(best_ci)
                fsub = raw_val_test_feat[q_test == qid]
                fsub_valid = fsub[~np.isnan(fsub)]
                q_info.append({
                    "quartile": f"Q{qid+1}",
                    "n_test_users": int(np.sum(q_test == qid)),
                    "median_feature": round(float(np.median(fsub_valid)), 5) if len(fsub_valid) else 0.0,
                    "best_ci": best_ci,
                    "best_tau": t_b,
                    "best_alpha": a_b,
                    "val_ndcg10": round(float(means[best_ci]), 4),
                })
            return q_info, chosen_cfgs

        gap_q_info, gap_chosen = summarize_quartiles(q_gap_val, q_gap_test, ustats_test["med_gap"])
        len_q_info, len_chosen = summarize_quartiles(q_len_val, q_len_test, ustats_test["hist_len"].astype(np.float64))

        global_best_ci = int(np.argmax(np.mean(val_mat, axis=1)))
        needed_cis = gap_chosen | len_chosen | {global_best_ci}
        test_mat = {}
        for ci in sorted(needed_cis):
            t_c, a_c = ml_cfgs[ci]
            wt = eval_temporal_kernel(pre_test["src_dt"], t_c, "ML_Exact", a_c)
            Pt_np, Pt_g, Kt, KTt = fit_tale_gram(pre_test, n_items, reg_w, beta, wt)
            (mn10, _), (un10, _) = eval_with_gram(Pt_np, Pt_g, Kt, KTt, X_pos_test, tgt_pos_t, seen_pos_t, n_items, prim_unm)
            test_mat[ci] = un10 if prim_unm else mn10
            free_gram(Pt_np, Pt_g, Kt, KTt)

        global_test_vec = test_mat[global_best_ci]
        gap_adapt_vec = np.zeros(n_users, dtype=np.float64)
        for qid, qi in enumerate(gap_q_info):
            tmask = q_gap_test == qid
            ci = qi["best_ci"]
            gap_adapt_vec[tmask] = test_mat[ci][tmask]
            qi["test_ndcg10_group_opt"] = round(float(np.mean(test_mat[ci][tmask])), 4)
            qi["test_ndcg10_global"] = round(float(np.mean(global_test_vec[tmask])), 4)
            qi["test_ml_minus_exp"] = round(float(np.mean(gain_train_only[tmask])), 4)

        len_adapt_vec = np.zeros(n_users, dtype=np.float64)
        for qid, qi in enumerate(len_q_info):
            tmask = q_len_test == qid
            ci = qi["best_ci"]
            len_adapt_vec[tmask] = test_mat[ci][tmask]
            qi["test_ndcg10_group_opt"] = round(float(np.mean(test_mat[ci][tmask])), 4)
            qi["test_ndcg10_global"] = round(float(np.mean(global_test_vec[tmask])), 4)
            qi["test_ml_minus_exp"] = round(float(np.mean(gain_train_only[tmask])), 4)

        gap_adapt_stat = paired_stat_test(gap_adapt_vec, global_test_vec)
        len_adapt_stat = paired_stat_test(len_adapt_vec, global_test_vec)

        results["p12_user_heterogeneity"][ds] = {
            "primary_mode": prim_mode,
            "global_opt_cfg": {"tau": ml_cfgs[global_best_ci][0], "alpha": ml_cfgs[global_best_ci][1]},
            "global_test_ndcg10": round(float(np.mean(global_test_vec)), 4),
            "gap_quartile_adaptive_test_ndcg10": round(float(np.mean(gap_adapt_vec)), 4),
            "gap_quartile_adaptive_vs_global": gap_adapt_stat,
            "gap_quartiles": gap_q_info,
            "len_quartile_adaptive_test_ndcg10": round(float(np.mean(len_adapt_vec)), 4),
            "len_quartile_adaptive_vs_global": len_adapt_stat,
            "len_quartiles": len_q_info,
            "spearman_tail_vs_gain": spearman_res,
        }
        print(
            f"  [{ds}] P1-2 User Het done ({time.time()-t_p12:.1f}s) | "
            f"Global={np.mean(global_test_vec):.4f}, GapQAdapt={np.mean(gap_adapt_vec):.4f} "
            f"(p={gap_adapt_stat['p_wilcoxon']:.3g}), "
            f"Spearman(hill_xi)={spearman_res['Train-Only'].get('hill_xi', {}).get('spearman_rho')}, "
            f"Spearman(tail_ratio)={spearman_res['Train-Only'].get('tail_ratio_log10', {}).get('spearman_rho')}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # P1-2 Part C: Foursquare-TKY Ground-Truth Venue Category Verification
        # ------------------------------------------------------------------
        if ds == "Foursquare-TKY":
            idx2rawcat = load_fsq_item_categories()
            macro_groups = {}
            fine_groups = {}
            for u, seq in enumerate(seqs):
                tr = seq[:-1]
                tgt_it = seq[-1][1]
                raw_cat = idx2rawcat.get(tgt_it, "UNKNOWN")
                macro = map_fsq_macro_category(raw_cat)
                seen_ts = [x[0] for x in tr if x[1] == tgt_it]
                is_rep = len(seen_ts) > 0
                revisit_gap = (seq[-1][0] - seen_ts[-1]) / 86400.0 if is_rep else np.nan
                macro_groups.setdefault(macro, []).append((u, is_rep, revisit_gap, raw_cat))
                fine_groups.setdefault(raw_cat, []).append((u, is_rep, revisit_gap))

            ml_u = per_user_scores["unmasked"]["Train-Only"]["ML_Exact"]
            ex_u = per_user_scores["unmasked"]["Train-Only"]["Pure_Exp"]
            tl_u = per_user_scores["unmasked"]["Train-Only"]["TALE_Clipped"]
            ml_b = per_user_scores["unmasked"]["Both"]["ML_Exact"]
            ex_b = per_user_scores["unmasked"]["Both"]["Pure_Exp"]

            item_pop = Counter(x[1] for s in seqs for x in s[:-1])
            tgt_pops = np.array([item_pop[s[-1][1]] for s in seqs])
            pop_med = float(np.median(tgt_pops))

            macro_summary = {}
            for macro, rows in sorted(macro_groups.items(), key=lambda kv: -len(kv[1])):
                us = np.array([r[0] for r in rows], dtype=np.int32)
                reps = np.array([r[1] for r in rows], dtype=bool)
                gaps = np.array([r[2] for r in rows], dtype=np.float64)
                valid_gaps = gaps[~np.isnan(gaps)]
                longtail_frac = float(np.mean(tgt_pops[us] <= pop_med)) * 100.0
                st_ex = paired_stat_test(ml_u[us], ex_u[us])
                st_tl = paired_stat_test(ml_u[us], tl_u[us])
                st_both = paired_stat_test(ml_b[us], ex_b[us])
                top_sub = Counter(r[3] for r in rows).most_common(5)
                macro_summary[macro] = {
                    "n_users": int(len(us)),
                    "repeat_rate_pct": round(float(np.mean(reps)) * 100.0, 2),
                    "longtail_target_pct": round(longtail_frac, 2),
                    "median_revisit_gap_days": round(float(np.median(valid_gaps)), 3) if len(valid_gaps) else None,
                    "Pure_Exp_ndcg10": round(float(np.mean(ex_u[us])), 3),
                    "TALE_Clip_ndcg10": round(float(np.mean(tl_u[us])), 3),
                    "ML_Exact_ndcg10": round(float(np.mean(ml_u[us])), 3),
                    "ML_minus_Exp": st_ex,
                    "ML_minus_TALE": st_tl,
                    "Both_ML_minus_Exp": st_both,
                    "top_raw_categories": top_sub,
                }

            fine_summary = {}
            for fcat, rows in sorted(fine_groups.items(), key=lambda kv: -len(kv[1])):
                if len(rows) < 15:
                    continue
                us = np.array([r[0] for r in rows], dtype=np.int32)
                reps = np.array([r[1] for r in rows], dtype=bool)
                st_ex = paired_stat_test(ml_u[us], ex_u[us])
                fine_summary[fcat] = {
                    "macro": map_fsq_macro_category(fcat),
                    "n_users": int(len(us)),
                    "repeat_rate_pct": round(float(np.mean(reps)) * 100.0, 2),
                    "longtail_target_pct": round(float(np.mean(tgt_pops[us] <= pop_med)) * 100.0, 2),
                    "Pure_Exp_ndcg10": round(float(np.mean(ex_u[us])), 3),
                    "ML_Exact_ndcg10": round(float(np.mean(ml_u[us])), 3),
                    "ML_minus_Exp_diff": st_ex["abs_diff"],
                    "ci95": st_ex["ci95_abs"],
                    "p_wilcoxon": st_ex["p_wilcoxon"],
                }

            results["p12_fsq_venue_categories"] = {
                "macro_categories": macro_summary,
                "fine_categories_n15plus": fine_summary,
            }
            print("  [Foursquare-TKY] Venue Macro-Category Breakdown:", flush=True)
            for mk, mv in macro_summary.items():
                print(
                    f"    {mk:28s} n={mv['n_users']:4d} | Rep={mv['repeat_rate_pct']:5.1f}% | "
                    f"LT={mv['longtail_target_pct']:5.1f}% | Exp={mv['Pure_Exp_ndcg10']:5.2f} -> "
                    f"ML={mv['ML_Exact_ndcg10']:5.2f} ({mv['ML_minus_Exp']['abs_diff']:+.3f}, "
                    f"p={mv['ML_minus_Exp']['p_wilcoxon']:.2e})",
                    flush=True,
                )

        # Save incremental checkpoint after every dataset
        with open(OUT_JSON, "w", encoding="utf-8") as fw:
            json.dump(results, fw, indent=2)
        print(f"  Saved checkpoint -> {OUT_JSON} (elapsed {time.time()-t_global:.1f}s)", flush=True)

    print(f"\nALL V3 PART 1 EXPERIMENTS COMPLETE in {time.time()-t_global:.1f}s!", flush=True)


if __name__ == "__main__":
    run_all()
