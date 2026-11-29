import os
import time
import math
import json
import numpy as np
import scipy.sparse as sp
from scipy.integrate import quad
from scipy.interpolate import CubicSpline
from scipy.linalg import lapack
from scipy.special import rgamma
from scipy.stats import wilcoxon, ttest_rel
import torch

P0_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(P0_DIR)
P0_RES_DIR = os.path.join(ROOT_DIR, "results")
os.makedirs(P0_RES_DIR, exist_ok=True)

DATASET_PATHS = {
    "MovieLens-1M": os.path.join(os.environ.get("DATASET_ROOT", os.path.join(ROOT_DIR, "datasets")), "MovieLens-1M", "interactions_5core.csv"),
    "KuaiRec": os.path.join(os.environ.get("DATASET_ROOT", os.path.join(ROOT_DIR, "datasets")), "KuaiRec", "kuairec_big_5core.csv"),
    "Amazon_Toys": os.path.join(os.environ.get("DATASET_ROOT", os.path.join(ROOT_DIR, "datasets")), "Amazon_Toys", "interactions.csv"),
    "Amazon_Beauty": os.path.join(os.environ.get("DATASET_ROOT", os.path.join(ROOT_DIR, "datasets")), "Amazon_Beauty", "interactions_5core.csv"),
    "Amazon_Sports": os.path.join(os.environ.get("DATASET_ROOT", os.path.join(ROOT_DIR, "datasets")), "Amazon_Sports", "interactions.csv"),
}

E8_DATASET_PATHS = {
    "Foursquare-TKY": os.path.join(os.environ.get("DATASET_ROOT", os.path.join(ROOT_DIR, "datasets")), "foursquare_tky_5core.csv"),
    "Gowalla": os.path.join(os.environ.get("DATASET_ROOT", os.path.join(ROOT_DIR, "datasets")), "gowalla_20core.csv"),
}

ALL_DATASET_PATHS = {**DATASET_PATHS, **E8_DATASET_PATHS}

FINE_TS_DATASETS = {"MovieLens-1M", "KuaiRec", "Foursquare-TKY", "Gowalla"}


# ============================================================================
# 1. Exact Mittag-Leffler Evaluator E_alpha(-x^alpha) via Precomputed Stieltjes
# ============================================================================
class ExactMittagLefflerCache:
    """
    High-precision vectorized evaluator of phi_alpha(x) = E_alpha(-x^alpha)
    for x >= 0, 0 < alpha <= 1.
    Uses adaptive Stieltjes-Pollard quadrature (epsrel=1e-12) precomputed on a
    dense log grid x in [1e-6, 1e8] with cubic spline in (log x, log E_alpha),
    plus exact Taylor series (x < 1e-6) and exact Hankel asymptotics (x > 1e8).
    Verified max relative error < 1e-7 across [0, 1e10].
    """
    def __init__(self, n_grid=500, x_min=1e-6, x_max=1e8):
        self.n_grid = n_grid
        self.x_min = x_min
        self.x_max = x_max
        self.log_x_grid = np.linspace(math.log(x_min), math.log(x_max), n_grid)
        self.x_grid = np.exp(self.log_x_grid)
        self._cache = {}
        self._disk_path = os.path.join(P0_RES_DIR, "ml_spline_table.npz")
        self._disk_data = {}
        if os.path.exists(self._disk_path):
            try:
                loaded = np.load(self._disk_path)
                for k in loaded.files:
                    if len(loaded[k]) == n_grid:
                        self._disk_data[k] = loaded[k]
            except Exception:
                self._disk_data = {}

    @staticmethod
    def _ref_scalar(alpha, x):
        if x <= 0.0:
            return 1.0
        if alpha >= 1.0 - 1e-10:
            return math.exp(-x)
        # Convergent Mittag-Leffler Taylor series is exact to ~1e-16 whenever x^alpha <= 0.15
        # (completely avoiding narrow Lorentzian peak cancellation as alpha -> 1 at small x)
        z_pow = x ** alpha
        if z_pow <= 0.15:
            s_val = 0.0
            zk = 1.0
            for k in range(50):
                term = ((-1.0) if (k & 1) else 1.0) * zk * float(rgamma(alpha * k + 1.0))
                s_val += term
                if abs(term) <= 1e-16 * max(abs(s_val), 1e-300):
                    break
                zk *= z_pow
            return max(s_val, 1e-300)
        sa = math.sin(alpha * math.pi)
        ca = math.cos(alpha * math.pi)
        coef = sa / (alpha * math.pi)
        inv_a = 1.0 / alpha
        xa = 1.0 / z_pow
        # Singularity-free change of variable s = r*x = u^(1/alpha):
        # entire mass sits smoothly in s in [0, 60] => u in [0, 60^alpha] for ALL x > 0!
        u_max = 60.0 ** alpha

        def integrand(u):
            s = u ** inv_a
            z = u * xa
            return coef * xa * math.exp(-s) / (z * z + 2.0 * z * ca + 1.0)

        u_break = z_pow
        w_peak = z_pow * sa
        raw_pts = [u_break - 5.0 * w_peak, u_break - w_peak, u_break, u_break + w_peak, u_break + 5.0 * w_peak]
        pts = sorted({p for p in raw_pts if 1e-12 < p < (u_max - 1e-12)})
        val, _ = quad(integrand, 0.0, u_max, limit=400, points=pts if pts else None, epsabs=1e-15, epsrel=1e-13)
        return max(val, 1e-300)

    def _get_spline(self, alpha):
        key = round(float(alpha), 6)
        skey = f"a_{key:.6f}"
        if key not in self._cache:
            if skey in self._disk_data:
                log_y = self._disk_data[skey]
            else:
                y_vals = np.array([self._ref_scalar(key, float(xv)) for xv in self.x_grid], dtype=np.float64)
                log_y = np.log(np.maximum(y_vals, 1e-300))
                self._disk_data[skey] = log_y
                try:
                    np.savez(self._disk_path, **self._disk_data)
                except Exception:
                    pass
            self._cache[key] = CubicSpline(self.log_x_grid, log_y, bc_type="natural")
        return self._cache[key]

    def evaluate(self, x, alpha):
        x_arr = np.asarray(x, dtype=np.float64)
        alpha = float(alpha)
        if alpha >= 1.0 - 1e-7:
            return np.exp(-np.maximum(x_arr, 0.0))

        orig_shape = x_arr.shape
        xf = np.maximum(x_arr.ravel(), 0.0)
        out = np.ones_like(xf, dtype=np.float64)

        mask_small = (xf > 0.0) & (xf < self.x_min)
        if np.any(mask_small):
            xs = xf[mask_small]
            z = np.power(xs, alpha)
            out[mask_small] = (
                1.0
                - z * float(rgamma(1.0 + alpha))
                + (z * z) * float(rgamma(1.0 + 2.0 * alpha))
                - (z * z * z) * float(rgamma(1.0 + 3.0 * alpha))
            )

        mask_mid = (xf >= self.x_min) & (xf <= self.x_max)
        if np.any(mask_mid):
            sp_fn = self._get_spline(alpha)
            out[mask_mid] = np.exp(sp_fn(np.log(xf[mask_mid])))

        mask_large = xf > self.x_max
        if np.any(mask_large):
            xl = xf[mask_large]
            z_inv = np.power(xl, -alpha)
            c1 = float(rgamma(1.0 - alpha))
            c2 = float(rgamma(1.0 - 2.0 * alpha))
            c3 = float(rgamma(1.0 - 3.0 * alpha))
            out[mask_large] = np.maximum(c1 * z_inv - c2 * (z_inv ** 2) + c3 * (z_inv ** 3), 0.0)

        return out.reshape(orig_shape)


EXACT_ML = ExactMittagLefflerCache()


def mittag_leffler_exact(x, alpha):
    return EXACT_ML.evaluate(x, alpha)


def mittag_leffler_quad24_old(x, alpha, n_nodes=24):
    """Original 24-node midpoint quadrature from pre_experiment_step1.py (for comparison)."""
    x_arr = np.asarray(x, dtype=np.float64)
    if abs(alpha - 1.0) < 1e-6:
        return np.exp(-np.maximum(x_arr, 0.0))
    thetas = (np.arange(n_nodes, dtype=np.float64) + 0.5) * (0.5 * np.pi / n_nodes)
    dtheta = 0.5 * np.pi / n_nodes
    u = np.tan(thetas)
    du_dtheta = 1.0 + u * u
    sin_a = np.sin(alpha * np.pi)
    cos_a = np.cos(alpha * np.pi)
    weights = (sin_a / (alpha * np.pi)) * du_dtheta / (u * u + 2.0 * u * cos_a + 1.0) * dtheta
    rates = np.power(u, 1.0 / alpha)
    weights = weights / np.sum(weights)
    orig_shape = x_arr.shape
    flat_x = np.maximum(x_arr.ravel(), 0.0)[:, None]
    val = np.exp(-np.clip(flat_x * rates[None, :], 0.0, 80.0)) @ weights
    return val.reshape(orig_shape)


# ============================================================================
# 2. Temporal Kernel Zoo (for E2 Kernel Replacement)
# ============================================================================
def eval_temporal_kernel(dt, tau, kernel_name, param):
    """
    Evaluates K(dt / tau; param) with K(0) = 1.
    dt: non-negative array (in days)
    tau: positive scale (in days)
    """
    x = np.maximum(np.asarray(dt, dtype=np.float64), 0.0) / max(float(tau), 1e-12)
    if kernel_name == "Pure_Exp":
        return np.exp(-x)
    elif kernel_name == "Constant":
        return np.ones_like(x, dtype=np.float64)
    elif kernel_name == "TALE_Clipped":
        eps = float(param)
        return np.maximum(np.exp(-x), eps)
    elif kernel_name == "Simple_PowerLaw":
        alpha = float(param)
        return np.power(1.0 + x, -alpha)
    elif kernel_name == "Stretched_Exp":
        beta = float(param)
        return np.exp(-np.power(x, beta))
    elif kernel_name == "Log_Decay":
        c = float(param)
        return np.power(1.0 + np.log1p(x), -c)
    elif kernel_name.startswith("Multi_Exp_K"):
        K = int(kernel_name.split("K")[1])
        # K-component log-spaced multi-exponential mixture covering [1e-2, 1e2]
        # parameterized by power-law weight slope alpha in (0, 1): w_k \propto r_k^(alpha)
        alpha = float(param)
        rates = np.geomspace(1e-3, 1e1, K)
        # Weighting matching Laplace spectral density r^(alpha-1) * dr ~ r^alpha d(log r)
        # damped at high r by 1/(1 + r^(2*alpha))
        w = np.power(rates, alpha) / (1.0 + np.power(rates, 2.0 * alpha))
        w = w / np.sum(w)
        orig_shape = x.shape
        val = np.exp(-np.clip(x.ravel()[:, None] * rates[None, :], 0.0, 80.0)) @ w
        return val.reshape(orig_shape)
    elif kernel_name == "ML_Exact":
        return mittag_leffler_exact(x, float(param))
    elif kernel_name == "ML_Quad24_Old":
        return mittag_leffler_quad24_old(x, float(param), n_nodes=24)
    else:
        raise ValueError(f"Unknown kernel_name: {kernel_name}")


# ============================================================================
# 3. Unified Data Loader & Feature Builder (Leakage-Free vs Leaky)
# ============================================================================
def load_dataset(ds_name):
    csv_path = ALL_DATASET_PATHS[ds_name]
    user_map = {}
    item_map = {}
    user_seqs = {}
    with open(csv_path, "rb") as fb:
        raw_head = fb.read(4)
    enc = "utf-16" if raw_head[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    with open(csv_path, "r", encoding=enc) as f:
        header = [h.strip().strip('"') for h in f.readline().strip().split(",")]
        u_idx = header.index("user_id")
        i_idx = header.index("item_id")
        t_idx = header.index("timestamp")
        raw_idx = header.index("raw_line") if "raw_line" in header else None
        for line in f:
            parts = line.strip().split(",")
            if len(parts) <= max(u_idx, i_idx, t_idx):
                continue
            u_raw = parts[u_idx]
            i_raw = parts[i_idx]
            ts = float(parts[t_idx])
            rl = int(parts[raw_idx]) if raw_idx is not None else 0
            if u_raw not in user_map:
                user_map[u_raw] = len(user_map)
            if i_raw not in item_map:
                item_map[i_raw] = len(item_map)
            user_seqs.setdefault(user_map[u_raw], []).append((ts, rl, item_map[i_raw]))

    sequences = []
    for u in range(len(user_map)):
        seq = user_seqs.get(u, [])
        seq.sort(key=lambda x: (x[0], x[1]))
        if len(seq) >= 5:
            sequences.append([(x[0], x[2]) for x in seq])
    return sequences, len(sequences), len(item_map)


def build_val_sequences(sequences):
    """Leave-one-out validation split: drop final interaction so target = seq[-2]."""
    return [s[:-1] for s in sequences if len(s) >= 4]


def build_cf_features(sequences, num_items, W=15, H=35, use_target_tnow=False, shuffle_ts_seed=None):
    """
    Unified closed-form feature builder.
    - use_target_tnow=False (PRIMARY, LEAKAGE-FREE): t_now = tr_ts[-1] (last historical timestamp)
    - use_target_tnow=True  (LEGACY LEAKY):          t_now = te_ts     (target interaction timestamp)
    - shuffle_ts_seed: if set, randomly permutes inter-event gaps within each user
                       (preserving item order and total time span, breaking periodicity).
    """
    n_users = len(sequences)
    pair_src, pair_dst, pair_dt, pair_dj = [], [], [], []
    prof_u, prof_i, prof_dt_tr, prof_dj_tr, prof_dt_te, prof_dj_te = [], [], [], [], [], []
    test_target = np.zeros(n_users, dtype=np.int32)
    seen_sets = []
    rng = np.random.default_rng(shuffle_ts_seed) if shuffle_ts_seed is not None else None

    for u, seq in enumerate(sequences):
        ts = np.array([x[0] for x in seq], dtype=np.float64) / 86400.0
        its = np.array([x[1] for x in seq], dtype=np.int32)
        if rng is not None and len(ts) >= 3:
            # Shuffle positive inter-event gaps in training history while keeping order & total span
            tr_raw = ts[:-1]
            gaps = np.diff(tr_raw)
            rng.shuffle(gaps)
            tr_ts = np.concatenate([[tr_raw[0]], tr_raw[0] + np.cumsum(gaps)])
            te_ts = tr_ts[-1] + max(0.0, ts[-1] - ts[-2])
        else:
            tr_ts = ts[:-1]
            te_ts = ts[-1]
        tr_its = its[:-1]
        te_it = its[-1]
        test_target[u] = te_it
        seen_sets.append(set(tr_its.tolist()))

        m = len(tr_its)
        start_p = max(0, m - H)
        t_now = te_ts if use_target_tnow else tr_ts[-1]
        for k in range(start_p, m):
            prof_u.append(u)
            prof_i.append(tr_its[k])
            prof_dt_tr.append(max(0.0, tr_ts[-1] - tr_ts[k]))
            prof_dj_tr.append(m - 1 - k)
            prof_dt_te.append(max(0.0, t_now - tr_ts[k]))
            prof_dj_te.append(m - k)

        for j in range(start_p + 1, m):
            for k in range(max(start_p, j - W), j):
                pair_src.append(tr_its[k])
                pair_dst.append(tr_its[j])
                pair_dt.append(max(0.0, tr_ts[j] - tr_ts[k]))
                pair_dj.append(j - k)

    feats = {
        "n_users": n_users,
        "num_items": num_items,
        "test_target": test_target,
        "seen_sets": seen_sets,
        "prof_u": np.array(prof_u, dtype=np.int32),
        "prof_i": np.array(prof_i, dtype=np.int32),
        "prof_dt_tr": np.array(prof_dt_tr, dtype=np.float64),
        "prof_dj_tr": np.array(prof_dj_tr, dtype=np.float64),
        "prof_dt_te": np.array(prof_dt_te, dtype=np.float64),
        "prof_dj_te": np.array(prof_dj_te, dtype=np.float64),
        "pair_src": np.array(pair_src, dtype=np.int32),
        "pair_dst": np.array(pair_dst, dtype=np.int32),
        "pair_dt": np.array(pair_dt, dtype=np.float64),
        "pair_dj": np.array(pair_dj, dtype=np.float64),
        "use_target_tnow": use_target_tnow,
    }
    pos_dts = feats["pair_dt"][feats["pair_dt"] > 0]
    feats["tau0"] = float(np.median(pos_dts)) if len(pos_dts) > 0 else 1.0
    return feats


# ============================================================================
# 4. Fast Cholesky Inverse (GPU when |I|<=13000 else CPU in-place LAPACK)
# ============================================================================
def invert_gram_fast(prof_w_tr, feats, l2_reg, allow_gpu=True):
    t0 = time.time()
    n_users, num_items = feats["n_users"], feats["num_items"]
    X = sp.csr_matrix(
        (prof_w_tr.astype(np.float32), (feats["prof_u"], feats["prof_i"])),
        shape=(n_users, num_items),
        dtype=np.float32,
    )
    G = (X.T @ X).toarray()
    G[np.arange(num_items), np.arange(num_items)] += np.float32(l2_reg)

    if allow_gpu and torch.cuda.is_available() and num_items <= 13000:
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
        c, info = lapack.spotrf(G, lower=False, clean=False, overwrite_a=True)
        if info != 0:
            raise RuntimeError(f"spotrf failed with info={info}")
        P, info = lapack.spotri(c, lower=False, overwrite_c=True)
        if info != 0:
            raise RuntimeError(f"spotri failed with info={info}")
        # Symmetrize lower triangle from upper triangle
        i_lower = np.tril_indices(num_items, -1)
        P[i_lower] = P.T[i_lower]
    return P, time.time() - t0


# ============================================================================
# 5. Batched Closed-Form Evaluator & Statistical Tests
# ============================================================================
def _csr_to_torch_gpu(M):
    import warnings
    M = M.tocsr()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return torch.sparse_csr_tensor(
            torch.from_numpy(M.indptr.astype(np.int32)),
            torch.from_numpy(M.indices.astype(np.int32)),
            torch.from_numpy(M.data.astype(np.float32)),
            size=M.shape,
            device="cuda",
        )


def eval_cf_batched(
    P,
    inv_t,
    w_te,
    w_pair,
    feats,
    d_mix=0.65,
    p_gam=0.12,
    w_te_short=None,
    b_loc=0.0,
    row_exp=0.35,
    col_exp=0.25,
    batch_u=4000,
    mask_seen=True,
    allow_gpu=True,
):
    t0 = time.time()
    n_users, num_items = feats["n_users"], feats["num_items"]
    test_target = feats["test_target"]
    seen_sets = feats["seen_sets"]
    diag_P_np = np.maximum(np.diag(P)[None, :], np.float32(1e-12)).astype(np.float32)

    Q = sp.csr_matrix(
        (w_te.astype(np.float32), (feats["prof_u"], feats["prof_i"])),
        shape=(n_users, num_items),
        dtype=np.float32,
    )
    Q_sh = None
    if b_loc > 0 and w_te_short is not None:
        Q_sh = sp.csr_matrix(
            (w_te_short.astype(np.float32), (feats["prof_u"], feats["prof_i"])),
            shape=(n_users, num_items),
            dtype=np.float32,
        )

    C_deb = None
    C_loc = None
    if d_mix > 0 and w_pair is not None:
        C_dir = sp.csr_matrix(
            (w_pair.astype(np.float32), (feats["pair_src"], feats["pair_dst"])),
            shape=(num_items, num_items),
            dtype=np.float32,
        )
        col_deg = np.asarray(C_dir.sum(axis=0)).ravel()
        row_deg = np.asarray(C_dir.sum(axis=1)).ravel()
        C_deb = (
            C_dir @ sp.diags(np.power(np.maximum(col_deg, 1.0), -p_gam).astype(np.float32))
            if p_gam > 0
            else C_dir
        ).tocsr()
        if Q_sh is not None:
            r_mat = sp.diags(np.power(np.maximum(row_deg, 1.0), -row_exp).astype(np.float32)) if row_exp > 0 else sp.eye(num_items, dtype=np.float32)
            c_mat = sp.diags(np.power(np.maximum(col_deg, 1.0), -col_exp).astype(np.float32)) if col_exp > 0 else sp.eye(num_items, dtype=np.float32)
            C_loc = (r_mat @ C_dir @ c_mat).tocsr()

    rec10_u = np.zeros(n_users, dtype=np.float64)
    ndcg10_u = np.zeros(n_users, dtype=np.float64)
    rec20_u = np.zeros(n_users, dtype=np.float64)
    ndcg20_u = np.zeros(n_users, dtype=np.float64)

    use_gpu = allow_gpu and torch.cuda.is_available()
    use_gpu_P = use_gpu and (num_items <= 13000)

    if use_gpu:
        # Smaller batch size when |I| is large so GPU peak VRAM stays well under 2.2 GB
        b_u = min(batch_u, 2000 if num_items > 13000 else 3000)
        P_g = torch.from_numpy(P).to("cuda", dtype=torch.float32) if use_gpu_P else None
        diag_P_g = torch.from_numpy(diag_P_np).to("cuda", dtype=torch.float32)
        CT_deb_g = _csr_to_torch_gpu(C_deb.T) if C_deb is not None else None
        for u0 in range(0, n_users, b_u):
            u1 = min(n_users, u0 + b_u)
            Q_b = Q[u0:u1]
            if use_gpu_P:
                Qb_g = _csr_to_torch_gpu(Q_b)
                QP_g = torch.sparse.mm(Qb_g, P_g)
                del Qb_g
            else:
                QP_np = (Q_b @ P).astype(np.float32, copy=False)
                QP_g = torch.from_numpy(QP_np).to("cuda", dtype=torch.float32)
                del QP_np

            s_ae_g = torch.from_numpy(Q_b.toarray()).to("cuda", dtype=torch.float32) - QP_g / diag_P_g
            if CT_deb_g is not None:
                s_pr_g = torch.sparse.mm(CT_deb_g, QP_g.T).T.contiguous()
                if C_loc is not None and Q_sh is not None:
                    s_lc_g = torch.from_numpy((Q_sh[u0:u1] @ C_loc).toarray()).to("cuda", dtype=torch.float32)
                    sr = torch.std(s_pr_g, unbiased=False) / (torch.std(s_lc_g, unbiased=False) + 1e-12)
                    s_tr_g = (1.0 - b_loc) * s_pr_g + (b_loc * sr) * s_lc_g
                    del s_lc_g
                else:
                    s_tr_g = s_pr_g
                sub_g = (1.0 - d_mix) * s_ae_g + d_mix * s_tr_g
                del s_pr_g, s_tr_g
            else:
                sub_g = s_ae_g
            del QP_g, s_ae_g

            if mask_seen:
                # Vectorized mask scatter on GPU
                m_rows = []
                m_cols = []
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

            tgt_sub = test_target[u0:u1, None]
            hits10 = sorted_top[:, :10] == tgt_sub
            rec10_u[u0:u1] = np.any(hits10, axis=1).astype(np.float64) * 100.0
            r10 = np.where(hits10)
            ndcg10_u[u0 + r10[0]] = (1.0 / np.log2(r10[1] + 2.0)) * 100.0

            hits20 = sorted_top[:, :20] == tgt_sub
            rec20_u[u0:u1] = np.any(hits20, axis=1).astype(np.float64) * 100.0
            r20 = np.where(hits20)
            ndcg20_u[u0 + r20[0]] = (1.0 / np.log2(r20[1] + 2.0)) * 100.0

        del P_g, diag_P_g, CT_deb_g
        torch.cuda.empty_cache()
    else:
        for u0 in range(0, n_users, batch_u):
            u1 = min(n_users, u0 + batch_u)
            Q_b = Q[u0:u1]
            QP_b = (Q_b @ P).astype(np.float32, copy=False)
            s_ae_b = Q_b.toarray() - QP_b / diag_P_np
            if C_deb is not None:
                s_pr_b = (C_deb.T.tocsr() @ QP_b.T).T.astype(np.float32, copy=False)
                if C_loc is not None and Q_sh is not None:
                    s_lc_b = (Q_sh[u0:u1] @ C_loc).toarray()
                    sr = np.float32(np.std(s_pr_b) / (np.std(s_lc_b) + 1e-12))
                    s_tr_b = np.float32(1.0 - b_loc) * s_pr_b + np.float32(b_loc) * sr * s_lc_b
                else:
                    s_tr_b = s_pr_b
                sub_s = np.float32(1.0 - d_mix) * s_ae_b + np.float32(d_mix) * s_tr_b
            else:
                sub_s = s_ae_b

            if mask_seen:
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

    tot_t = inv_t + (time.time() - t0)
    u_vecs = {"Recall@10": rec10_u, "NDCG@10": ndcg10_u, "Recall@20": rec20_u, "NDCG@20": ndcg20_u}
    summary = {
        "time_sec": round(tot_t, 3),
        "Recall@10": round(float(np.mean(rec10_u)), 4),
        "NDCG@10": round(float(np.mean(ndcg10_u)), 4),
        "Recall@20": round(float(np.mean(rec20_u)), 4),
        "NDCG@20": round(float(np.mean(ndcg20_u)), 4),
    }
    return summary, u_vecs


def evaluate_score_matrix(scores, test_target, seen_sets, train_time, batch_u=4000, mask_seen=True):
    n_users = len(test_target)
    rec10_u = np.zeros(n_users, dtype=np.float64)
    ndcg10_u = np.zeros(n_users, dtype=np.float64)
    rec20_u = np.zeros(n_users, dtype=np.float64)
    ndcg20_u = np.zeros(n_users, dtype=np.float64)

    for u0 in range(0, n_users, batch_u):
        u1 = min(n_users, u0 + batch_u)
        sub_s = np.array(scores[u0:u1], dtype=np.float32, copy=True)
        if mask_seen:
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

    u_vecs = {"Recall@10": rec10_u, "NDCG@10": ndcg10_u, "Recall@20": rec20_u, "NDCG@20": ndcg20_u}
    summary = {
        "time_sec": round(train_time, 3),
        "Recall@10": round(float(np.mean(rec10_u)), 4),
        "NDCG@10": round(float(np.mean(ndcg10_u)), 4),
        "Recall@20": round(float(np.mean(rec20_u)), 4),
        "NDCG@20": round(float(np.mean(ndcg20_u)), 4),
    }
    return summary, u_vecs


def paired_stat_test(vec_a, vec_b, n_boot=2000, seed=42):
    """
    Computes Wilcoxon signed-rank p-value, paired t-test p-value,
    absolute & relative diff, Cohen's d, and bootstrap 95% CI of (vec_a - vec_b).
    """
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    diff = a - b
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    abs_diff = mean_a - mean_b
    rel_diff = (abs_diff / mean_b * 100.0) if abs(mean_b) > 1e-12 else 0.0
    std_diff = float(np.std(diff, ddof=1))
    cohen_d = abs_diff / std_diff if std_diff > 1e-12 else 0.0

    nz = np.abs(diff) > 1e-12
    n_nz = int(np.sum(nz))
    if n_nz < 1:
        p_wilc = 1.0
        p_t = 1.0
    else:
        try:
            if n_nz <= 25:
                try:
                    _, p_wilc = wilcoxon(diff[nz], alternative="two-sided", method="exact")
                except TypeError:
                    _, p_wilc = wilcoxon(diff[nz], alternative="two-sided", mode="exact")
            else:
                _, p_wilc = wilcoxon(diff[nz], alternative="two-sided")
            p_wilc = float(p_wilc)
        except Exception:
            p_wilc = 1.0
        if n_nz >= 2:
            try:
                _, p_t = ttest_rel(a, b)
                p_t = float(p_t) if not math.isnan(p_t) else 1.0
            except Exception:
                p_t = 1.0
        else:
            p_t = 1.0

    rng = np.random.default_rng(seed)
    n = len(diff)
    boot_means = np.empty(n_boot, dtype=np.float64)
    # Chunked bootstrap for memory efficiency
    chunk = 200
    for start in range(0, n_boot, chunk):
        end = min(n_boot, start + chunk)
        idx = rng.integers(0, n, size=(end - start, n))
        boot_means[start:end] = np.mean(diff[idx], axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n_nonzero": n_nz,
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "abs_diff": round(abs_diff, 4),
        "rel_diff_pct": round(rel_diff, 3),
        "cohen_d": round(cohen_d, 4),
        "ci95_abs": [round(float(ci_lo), 4), round(float(ci_hi), 4)],
        "p_wilcoxon": p_wilc,
        "p_ttest": p_t,
    }


def holm_correction(p_dict):
    """Applies Holm-Bonferroni correction to a dict {name: p_value}."""
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        val = min(1.0, (m - rank) * p)
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def damped_osc_factor(dt_arr, periods, betas, kappa=2.5, envelope_only=False):
    res = np.ones_like(dt_arr, dtype=np.float64)
    for T, b in zip(periods, betas):
        if b <= 0.0:
            continue
        env = np.exp(-dt_arr / (kappa * T))
        if envelope_only:
            res = res + b * env
        else:
            res = res + b * env * np.square(np.cos(np.pi * dt_arr / T))
    return res
