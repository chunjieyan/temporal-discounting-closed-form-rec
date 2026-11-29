import os
import gc
import time
import json
import math
import zipfile
import gzip
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core import (
    P0_DIR,
    P0_RES_DIR,
    ALL_DATASET_PATHS,
    load_dataset,
)
from run_e1_neural_gpu import (
    SeqDatasetPack,
    UnifiedSeqRecModel,
    chunked_full_ce_loss,
    evaluate_gpu_model,
    train_and_eval_one_seed,
)

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def load_or_build_item_coords(ds_name):
    """
    Returns array of shape (num_items + 1, 2) with (lat_rad, lon_rad) in float32,
    1-indexed matching SeqDatasetPack (index 0 = padding).
    Uses exact item_map ordering from core.load_dataset(ds_name).
    """
    cache_path = os.path.join(P0_DIR, "datasets", f"{ds_name}_item_coords_rad.npy")
    if os.path.exists(cache_path):
        return np.load(cache_path)

    csv_path = ALL_DATASET_PATHS[ds_name]
    item_map = {}
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        header = [h.strip().strip('"') for h in f.readline().strip().split(",")]
        i_idx = header.index("item_id")
        for line in f:
            parts = line.strip().split(",")
            if len(parts) <= i_idx:
                continue
            it = parts[i_idx]
            if it not in item_map:
                item_map[it] = len(item_map)

    coords = np.zeros((len(item_map) + 1, 2), dtype=np.float32)
    found = set()
    ds_dir = os.path.join(P0_DIR, "datasets")

    if ds_name == "Foursquare-TKY":
        with zipfile.ZipFile(os.path.join(ds_dir, "dataset_tsmc2014.zip")) as z:
            tky_name = [n for n in z.namelist() if "TKY" in n][0]
            with z.open(tky_name) as f:
                for raw in f:
                    parts = raw.decode("latin-1").rstrip("\n").split("\t")
                    if len(parts) < 6:
                        continue
                    vid = parts[1]
                    if vid in item_map and vid not in found:
                        idx1 = item_map[vid] + 1
                        coords[idx1, 0] = math.radians(float(parts[4]))
                        coords[idx1, 1] = math.radians(float(parts[5]))
                        found.add(vid)
    elif ds_name == "Gowalla":
        with gzip.open(os.path.join(ds_dir, "loc-gowalla_totalCheckins.txt.gz"), "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 5:
                    continue
                vid = parts[4]
                if vid in item_map and vid not in found:
                    idx1 = item_map[vid] + 1
                    coords[idx1, 0] = math.radians(float(parts[2]))
                    coords[idx1, 1] = math.radians(float(parts[3]))
                    found.add(vid)
    else:
        raise ValueError(f"Coordinates unsupported for {ds_name}")

    print(f"  [Coords] {ds_name}: mapped {len(found)}/{len(item_map)} items ({100.0*len(found)/len(item_map):.2f}%)", flush=True)
    np.save(cache_path, coords)
    return coords


class FlashbackDatasetPack:
    """
    Strictly causal Leave-One-Out pack for Flashback (Yang et al., IJCAI 2020):
      - Stores exact user_id per window, item_ids (1-indexed), and exact timestamps in DAYS
        relative to window start (so cos(2*pi*dt_days) has exact 24h circadian period!).
      - Zero target-timestamp or target-location leakage!
    """
    def __init__(self, sequences, num_items, coords_rad, max_len=100):
        self.num_items = num_items
        self.n_users = len(sequences)
        self.max_len = max_len
        self.coords_rad = torch.from_numpy(coords_rad)  # (V+1, 2)

        tr_u, tr_in, tr_tgt, tr_days = [], [], [], []
        val_in = np.zeros((self.n_users, max_len), dtype=np.int64)
        val_days = np.zeros((self.n_users, max_len), dtype=np.float32)
        val_tgt = np.zeros(self.n_users, dtype=np.int64)
        val_seen = []

        te_in = np.zeros((self.n_users, max_len), dtype=np.int64)
        te_days = np.zeros((self.n_users, max_len), dtype=np.float32)
        te_tgt = np.zeros(self.n_users, dtype=np.int64)
        te_seen = []

        stride = max(max_len // 2, 1)

        def pack_w(its_1, ts_d):
            L = len(its_1)
            ai = np.zeros(max_len, dtype=np.int64)
            ad = np.zeros(max_len, dtype=np.float32)
            ai[max_len - L:] = its_1
            ad[max_len - L:] = (ts_d - ts_d[0]).astype(np.float32)
            return ai, ad

        for u, s in enumerate(sequences):
            ts_all = np.array([x[0] for x in s], dtype=np.float64) / 86400.0
            its_all = np.array([x[1] for x in s], dtype=np.int64) + 1

            # Val
            vh_i, vh_t = its_all[:-2], ts_all[:-2]
            val_tgt[u] = int(its_all[-2])
            val_seen.append(vh_i.tolist())
            val_in[u], val_days[u] = pack_w(vh_i[-max_len:], vh_t[-max_len:])

            # Test
            th_i, th_t = its_all[:-1], ts_all[:-1]
            te_tgt[u] = int(its_all[-1])
            te_seen.append(th_i.tolist())
            te_in[u], te_days[u] = pack_w(th_i[-max_len:], th_t[-max_len:])

            # Train windows strictly from seq[:-2]
            m = len(vh_i)
            if m < 2:
                continue
            win_starts = [0] if m <= max_len + 1 else (list(range(0, m - max_len - 1, stride)) + [m - max_len - 1])
            for st in win_starts:
                sub_i = vh_i[st : st + max_len + 1]
                sub_t = vh_t[st : st + max_len + 1]
                in_i, tg_i, in_t = sub_i[:-1], sub_i[1:], sub_t[:-1]
                L = len(in_i)
                ai, ad = pack_w(in_i, in_t)
                atg = np.zeros(max_len, dtype=np.int64)
                atg[max_len - L:] = tg_i
                tr_u.append(u)
                tr_in.append(ai)
                tr_tgt.append(atg)
                tr_days.append(ad)

        self.tr_u = torch.tensor(tr_u, dtype=torch.long)
        self.tr_in = torch.from_numpy(np.stack(tr_in))
        self.tr_tgt = torch.from_numpy(np.stack(tr_tgt))
        self.tr_days = torch.from_numpy(np.stack(tr_days))

        self.val_u = torch.arange(self.n_users, dtype=torch.long)
        self.val_in = torch.from_numpy(val_in)
        self.val_days = torch.from_numpy(val_days)
        self.val_tgt = val_tgt
        self.val_seen = val_seen

        self.te_u = torch.arange(self.n_users, dtype=torch.long)
        self.te_in = torch.from_numpy(te_in)
        self.te_days = torch.from_numpy(te_days)
        self.te_tgt = te_tgt
        self.te_seen = te_seen


class FlashbackModel(nn.Module):
    """
    Faithful Flashback (Yang et al., IJCAI 2020):
      h_k = GRU(e_k, h_{k-1})
      w_{k,j} = hvc(dt_{k,j}) * exp(-alpha_t * dt_{k,j}) * exp(-beta_s * dist_km_{k,j})   (j <= k)
      where hvc(dt) = (1 + cos(2*pi*dt)) / 2  (exact 1-day periodicity),
      h_tilde_k = sum_{j<=k} w_{k,j} h_j / sum_{j<=k} w_{k,j}
      z_k = LayerNorm(W_h h_tilde_k + W_u p_u)
      logits = z_k @ E_item^T
    Supports variants:
      - use_spatial=True,  use_cosine=True  -> Full Flashback (IJCAI'20)
      - use_spatial=False, use_cosine=True  -> Flashback-TimeOnly (no GPS, same modality as SASRec/TALE)
      - use_spatial=True,  use_cosine=False -> Flashback-NoCosine (ablation isolating cosine factor!)
    """
    def __init__(self, n_users, num_items, coords_rad, d_model=64, dropout=0.2, alpha_t=0.1, beta_s=0.1, use_spatial=True, use_cosine=True):
        super().__init__()
        self.num_items = num_items
        self.d_model = d_model
        self.alpha_t = float(alpha_t)
        self.beta_s = float(beta_s) if use_spatial else 0.0
        self.use_spatial = use_spatial
        self.use_cosine = use_cosine

        self.item_emb = nn.Embedding(num_items + 1, d_model, padding_idx=0)
        self.user_emb = nn.Embedding(n_users, d_model)
        self.emb_drop = nn.Dropout(dropout)
        self.gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        self.out_proj = nn.Linear(2 * d_model, d_model)
        self.out_ln = nn.LayerNorm(d_model, eps=1e-8)
        self.out_drop = nn.Dropout(dropout)
        self.register_buffer("coords_rad", coords_rad)  # (V+1, 2)

        nn.init.normal_(self.item_emb.weight, std=0.02)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()
        nn.init.normal_(self.user_emb.weight, std=0.02)

    def encode(self, seq_in, ts_days, user_ids):
        # seq_in: (B, L), ts_days: (B, L) in days, user_ids: (B,)
        B, L = seq_in.shape
        device = seq_in.device
        pad_mask = (seq_in == 0)  # (B, L)

        x = self.emb_drop(self.item_emb(seq_in))
        h, _ = self.gru(x)  # (B, L, D)
        h = h.masked_fill(pad_mask.unsqueeze(-1), 0.0)

        # Pairwise elapsed time dt[b, k, j] = max(0, ts[b, k] - ts[b, j]) in days
        dt = (ts_days.unsqueeze(2) - ts_days.unsqueeze(1)).clamp(min=0.0)  # (B, L, L)
        # Temporal decay in float32 for numerical accuracy
        log_w = -self.alpha_t * dt.float()

        if self.use_spatial and self.beta_s > 0.0:
            c = self.coords_rad[seq_in]  # (B, L, 2) lat, lon in radians
            lat = c[:, :, 0]
            lon = c[:, :, 1]
            dlat = lat.unsqueeze(2) - lat.unsqueeze(1)
            dlon = lon.unsqueeze(2) - lon.unsqueeze(1)
            a = torch.sin(0.5 * dlat).pow(2) + torch.cos(lat.unsqueeze(2)) * torch.cos(lat.unsqueeze(1)) * torch.sin(0.5 * dlon).pow(2)
            dist_km = 2.0 * 6371.0 * torch.asin(torch.sqrt(a.clamp(min=0.0, max=1.0)))
            log_w = log_w - self.beta_s * dist_km.float()

        w = torch.exp(log_w.clamp(min=-40.0, max=0.0))
        if self.use_cosine:
            hvc = 0.5 * (1.0 + torch.cos(2.0 * math.pi * dt.float()))
            w = w * hvc

        # Strictly causal (j <= k) and non-padded keys
        causal_ok = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool))  # (L, L)
        key_valid = (~pad_mask).unsqueeze(1) & causal_ok.unsqueeze(0)  # (B, L, L)
        w = w * key_valid.float()
        # Ensure diagonal has at least tiny positive self-weight for valid positions
        eye = torch.eye(L, device=device, dtype=torch.float32).unsqueeze(0)
        w = w + eye * (~pad_mask).unsqueeze(1).float() * 1e-6

        w_norm = w / (w.sum(dim=-1, keepdim=True) + 1e-8)  # (B, L, L)
        h_fb = torch.bmm(w_norm.to(h.dtype), h)  # (B, L, D)

        u_vec = self.user_emb(user_ids).unsqueeze(1).expand(B, L, self.d_model)
        z = self.out_ln(self.out_drop(self.out_proj(torch.cat([h_fb, u_vec], dim=-1))))
        return z

    def item_weight(self):
        return self.item_emb.weight[1 : self.num_items + 1]


@torch.no_grad()
def evaluate_flashback(model, u_ids, seq_in, ts_days, targets, seen_sets, device, batch_size=256, mask_seen=True):
    model.eval()
    n_users = len(targets)
    w_all = model.item_weight()
    rec10 = np.zeros(n_users, dtype=np.float64)
    ndcg10 = np.zeros(n_users, dtype=np.float64)
    rec20 = np.zeros(n_users, dtype=np.float64)
    ndcg20 = np.zeros(n_users, dtype=np.float64)

    for u0 in range(0, n_users, batch_size):
        u1 = min(n_users, u0 + batch_size)
        sb = seq_in[u0:u1].to(device, non_blocking=True)
        db = ts_days[u0:u1].to(device, non_blocking=True)
        ub = u_ids[u0:u1].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            h_last = model.encode(sb, db, ub)[:, -1, :]
            scores = torch.matmul(h_last, w_all.T).float()
        if mask_seen:
            mr, mc = [], []
            for idx_b, u in enumerate(range(u0, u1)):
                for it_1 in seen_sets[u]:
                    if 1 <= it_1 <= model.num_items:
                        mr.append(idx_b)
                        mc.append(it_1 - 1)
            if mr:
                scores[torch.tensor(mr, device=device, dtype=torch.long), torch.tensor(mc, device=device, dtype=torch.long)] = -1e9
        _, topk = torch.topk(scores, 20, dim=1)
        st = topk.cpu().numpy() + 1  # 1-indexed
        tgt = targets[u0:u1, None]
        h10 = st[:, :10] == tgt
        rec10[u0:u1] = np.any(h10, axis=1).astype(np.float64) * 100.0
        r10 = np.where(h10)
        ndcg10[u0 + r10[0]] = (1.0 / np.log2(r10[1] + 2.0)) * 100.0
        h20 = st[:, :20] == tgt
        rec20[u0:u1] = np.any(h20, axis=1).astype(np.float64) * 100.0
        r20 = np.where(h20)
        ndcg20[u0 + r20[0]] = (1.0 / np.log2(r20[1] + 2.0)) * 100.0

    return {
        "Recall@10": round(float(np.mean(rec10)), 4),
        "NDCG@10": round(float(np.mean(ndcg10)), 4),
        "Recall@20": round(float(np.mean(rec20)), 4),
        "NDCG@20": round(float(np.mean(ndcg20)), 4),
    }


def train_flashback_one_seed(
    pack, d_model=64, dropout=0.2, lr=1e-3, weight_decay=1e-4, batch_size=128,
    alpha_t=0.1, beta_s=0.1, use_spatial=True, use_cosine=True,
    max_epochs=100, patience=10, eval_every=2, min_epochs=20, seed=42, device="cuda",
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = FlashbackModel(
        n_users=pack.n_users,
        num_items=pack.num_items,
        coords_rad=pack.coords_rad,
        d_model=d_model,
        dropout=dropout,
        alpha_t=alpha_t,
        beta_s=beta_s,
        use_spatial=use_spatial,
        use_cosine=use_cosine,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    n_tr = pack.tr_in.shape[0]
    best_val = -1.0
    best_ep = 0
    best_state = None
    no_imp = 0
    use_amp = (device == "cuda")

    t0 = time.time()
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            sb = pack.tr_in[idx].to(device, non_blocking=True)
            tb = pack.tr_tgt[idx].to(device, non_blocking=True)
            db = pack.tr_days[idx].to(device, non_blocking=True)
            ub = pack.tr_u[idx].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                h = model.encode(sb, db, ub)
                valid = tb > 0
                loss = chunked_full_ce_loss(h[valid], tb[valid], model.item_weight())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        if ep % eval_every == 0 or ep == max_epochs:
            vm = evaluate_flashback(model, pack.val_u, pack.val_in, pack.val_days, pack.val_tgt, pack.val_seen, device, batch_size=256, mask_seen=False)
            if vm["NDCG@10"] > best_val + 1e-4:
                best_val = vm["NDCG@10"]
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            elif ep >= min_epochs:
                no_imp += eval_every
                if no_imp >= patience:
                    break

    train_time = time.time() - t0
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    te_m = evaluate_flashback(model, pack.te_u, pack.te_in, pack.te_days, pack.te_tgt, pack.te_seen, device, batch_size=256, mask_seen=True)
    te_u = evaluate_flashback(model, pack.te_u, pack.te_in, pack.te_days, pack.te_tgt, pack.te_seen, device, batch_size=256, mask_seen=False)
    for k, v in te_u.items():
        te_m[f"unmasked_{k}"] = v
    te_m["val_NDCG@10"] = round(best_val, 4)
    te_m["best_epoch"] = best_ep
    te_m["train_time_gpu_sec"] = round(train_time, 2)

    del model, opt, best_state
    if device == "cuda":
        torch.cuda.empty_cache()
    return te_m


def aggregate_seeds(seed_results, best_cfg):
    agg = {"best_cfg": best_cfg, "per_seed": seed_results}
    mets = [
        "Recall@10", "NDCG@10", "Recall@20", "NDCG@20",
        "unmasked_Recall@10", "unmasked_NDCG@10", "unmasked_Recall@20", "unmasked_NDCG@20",
        "train_time_gpu_sec",
    ]
    for met in mets:
        vals = [r[met] for r in seed_results]
        agg[f"{met}_mean"] = round(float(np.mean(vals)), 4)
        agg[f"{met}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)
    return agg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 102, 202])
    parser.add_argument("--max_epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"P1-3 Mobility Neural Suite (Flashback + Gowalla SASRec/TiSASRec) on {device}", flush=True)
    out_path = os.path.join(P0_RES_DIR, "v3_part2_neural_mobility_results.json")
    all_out = {}
    if os.path.exists(out_path):
        try:
            all_out = json.load(open(out_path, encoding="utf-8"))
        except Exception:
            all_out = {}

    def save():
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(all_out, f, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------------
    # PART A: Flashback variants on Foursquare-TKY & Gowalla (3 seeds)
    # ------------------------------------------------------------------
    fb_variants = [
        ("Flashback",          True,  True),
        ("Flashback_TimeOnly", False, True),
        ("Flashback_NoCosine", True,  False),
    ]

    for ds_name in ["Foursquare-TKY", "Gowalla"]:
        all_out.setdefault(ds_name, {})
        need_fb = [v for v in fb_variants if v[0] not in all_out[ds_name]]
        if need_fb:
            print(f"\n{'='*76}\nFLASHBACK SUITE ON {ds_name}\n{'='*76}", flush=True)
            seqs, n_u, n_i = load_dataset(ds_name)
            coords = load_or_build_item_coords(ds_name)
            fb_pack = FlashbackDatasetPack(seqs, n_i, coords, max_len=100)
            print(f"  Users={n_u:,}, Items={n_i:,}, TrainWindows={fb_pack.tr_in.shape[0]:,}", flush=True)

            for vname, use_sp, use_cos in need_fb:
                # Tune (d_model, beta_s) on seed 0
                if use_sp:
                    grid = [
                        {"d_model": 64,  "alpha_t": 0.1, "beta_s": 0.1},
                        {"d_model": 64,  "alpha_t": 0.1, "beta_s": 1.0},
                        {"d_model": 128, "alpha_t": 0.1, "beta_s": 0.1},
                    ]
                else:
                    grid = [
                        {"d_model": 64,  "alpha_t": 0.1, "beta_s": 0.0},
                        {"d_model": 128, "alpha_t": 0.1, "beta_s": 0.0},
                    ]
                best_cfg, best_v, best_r0 = None, -1.0, None
                for cfg in grid:
                    r0 = train_flashback_one_seed(
                        fb_pack, d_model=cfg["d_model"], dropout=0.2, lr=1e-3, batch_size=128,
                        alpha_t=cfg["alpha_t"], beta_s=cfg["beta_s"], use_spatial=use_sp, use_cosine=use_cos,
                        max_epochs=args.max_epochs, patience=args.patience, seed=args.seeds[0], device=device,
                    )
                    print(f"    [{ds_name} {vname} tune cfg={cfg}] val={r0['val_NDCG@10']:.3f} U-N@10={r0['unmasked_NDCG@10']:.3f} M-N@10={r0['NDCG@10']:.3f} ({r0['train_time_gpu_sec']:.1f}s)", flush=True)
                    if r0["val_NDCG@10"] > best_v:
                        best_v, best_cfg, best_r0 = r0["val_NDCG@10"], cfg, r0

                seed_res = [{"seed": args.seeds[0], **best_r0}]
                for sd in args.seeds[1:]:
                    rs = train_flashback_one_seed(
                        fb_pack, d_model=best_cfg["d_model"], dropout=0.2, lr=1e-3, batch_size=128,
                        alpha_t=best_cfg["alpha_t"], beta_s=best_cfg["beta_s"], use_spatial=use_sp, use_cosine=use_cos,
                        max_epochs=args.max_epochs, patience=args.patience, seed=sd, device=device,
                    )
                    seed_res.append({"seed": sd, **rs})
                    print(f"    [{ds_name} {vname} seed={sd}] ep={rs['best_epoch']} M-N@10={rs['NDCG@10']:.3f} U-N@10={rs['unmasked_NDCG@10']:.3f} ({rs['train_time_gpu_sec']:.1f}s)", flush=True)

                agg = aggregate_seeds(seed_res, best_cfg)
                all_out[ds_name][vname] = agg
                save()
                print(
                    f"  >>> {ds_name} {vname:18s} | M: R@10={agg['Recall@10_mean']:.2f}±{agg['Recall@10_std']:.2f} N@10={agg['NDCG@10_mean']:.2f}±{agg['NDCG@10_std']:.2f} | "
                    f"U: R@10={agg['unmasked_Recall@10_mean']:.2f}±{agg['unmasked_Recall@10_std']:.2f} N@10={agg['unmasked_NDCG@10_mean']:.2f}±{agg['unmasked_NDCG@10_std']:.2f}",
                    flush=True,
                )
            del fb_pack
            gc.collect()

    # ------------------------------------------------------------------
    # PART B: SASRec & TiSASRec on Gowalla (3 seeds, matching Foursquare-TKY protocol!)
    # ------------------------------------------------------------------
    ds_name = "Gowalla"
    all_out.setdefault(ds_name, {})
    need_seq = [m for m in ["SASRec", "TiSASRec"] if m not in all_out[ds_name]]
    if need_seq:
        print(f"\n{'='*76}\nGOWALLA NEURAL BASELINES (SASRec & TiSASRec, 3 SEEDS)\n{'='*76}", flush=True)
        seqs, n_u, n_i = load_dataset(ds_name)
        pack = SeqDatasetPack(seqs, n_i, max_len=100)
        print(f"  Users={n_u:,}, Items={n_i:,}, TrainWindows={pack.tr_in.shape[0]:,}, tau_med={pack.tau_med:.5f}d", flush=True)
        tune_grid = [
            {"d_model": 64,  "dropout": 0.2, "lr": 1e-3},
            {"d_model": 128, "dropout": 0.2, "lr": 1e-3},
        ]
        for mname in need_seq:
            bs_m = 128
            best_cfg, best_v, best_r0 = None, -1.0, None
            for cfg in tune_grid:
                r0, _ = train_and_eval_one_seed(
                    pack, mname, d_model=cfg["d_model"], dropout=cfg["dropout"], lr=cfg["lr"],
                    batch_size=bs_m, max_epochs=args.max_epochs, patience=args.patience,
                    min_epochs=20, seed=args.seeds[0], device=device, unmasked_eval=True,
                )
                print(f"    [Gowalla {mname} tune cfg={cfg}] val={r0['val_NDCG@10']:.3f} U-N@10={r0['unmasked_NDCG@10']:.3f} M-N@10={r0['NDCG@10']:.3f} ({r0['train_time_gpu_sec']:.1f}s)", flush=True)
                if r0["val_NDCG@10"] > best_v:
                    best_v, best_cfg, best_r0 = r0["val_NDCG@10"], cfg, r0
            seed_res = [{"seed": args.seeds[0], **best_r0}]
            for sd in args.seeds[1:]:
                rs, _ = train_and_eval_one_seed(
                    pack, mname, d_model=best_cfg["d_model"], dropout=best_cfg["dropout"], lr=best_cfg["lr"],
                    batch_size=bs_m, max_epochs=args.max_epochs, patience=args.patience,
                    min_epochs=20, seed=sd, device=device, unmasked_eval=True,
                )
                seed_res.append({"seed": sd, **rs})
                print(f"    [Gowalla {mname} seed={sd}] ep={rs['best_epoch']} M-N@10={rs['NDCG@10']:.3f} U-N@10={rs['unmasked_NDCG@10']:.3f} ({rs['train_time_gpu_sec']:.1f}s)", flush=True)
            agg = aggregate_seeds(seed_res, best_cfg)
            all_out[ds_name][mname] = agg
            save()
            print(
                f"  >>> Gowalla {mname:12s} | M: R@10={agg['Recall@10_mean']:.2f}±{agg['Recall@10_std']:.2f} N@10={agg['NDCG@10_mean']:.2f}±{agg['NDCG@10_std']:.2f} | "
                f"U: R@10={agg['unmasked_Recall@10_mean']:.2f}±{agg['unmasked_Recall@10_std']:.2f} N@10={agg['unmasked_NDCG@10_mean']:.2f}±{agg['unmasked_NDCG@10_std']:.2f}",
                flush=True,
            )

    print(f"\nALL P1-3 NEURAL MOBILITY EXPERIMENTS COMPLETE! Saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
