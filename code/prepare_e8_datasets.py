import os
import gzip
import time
from datetime import datetime
from collections import Counter
import numpy as np

DS_DIR = r".\p0_experiments\datasets"


def iterative_kcore(records, k_user=5, k_item=5, max_iter=20):
    """Iterative k-core filtering on list of (u, i, ts, rl)."""
    cur = records
    for it in range(max_iter):
        uc = Counter(r[0] for r in cur)
        ic = Counter(r[1] for r in cur)
        nxt = [r for r in cur if uc[r[0]] >= k_user and ic[r[1]] >= k_item]
        if len(nxt) == len(cur):
            break
        cur = nxt
    return cur


def write_csv_and_stats(name, records, out_csv):
    # Sort per user chronologically
    by_u = {}
    for u, it, ts, rl in records:
        by_u.setdefault(u, []).append((ts, rl, it))
    n_inter = 0
    n_repeat = 0
    n_same_ts = 0
    n_trans = 0
    items = set()
    with open(out_csv, "w", encoding="utf-8") as fw:
        fw.write("user_id,item_id,timestamp,raw_line\n")
        for u, seq in by_u.items():
            seq.sort(key=lambda x: (x[0], x[1]))
            seen = set()
            prev_ts = None
            for ts, rl, it in seq:
                if it in seen:
                    n_repeat += 1
                seen.add(it)
                if prev_ts is not None:
                    n_trans += 1
                    if ts == prev_ts:
                        n_same_ts += 1
                prev_ts = ts
                items.add(it)
                n_inter += 1
                fw.write(f"{u},{it},{ts:.1f},{rl}\n")
    rep_pct = 100.0 * n_repeat / max(n_inter, 1)
    same_pct = 100.0 * n_same_ts / max(n_trans, 1)
    print(
        f"[{name}] Saved {out_csv}\n"
        f"  Users={len(by_u):,}, Items={len(items):,}, Interactions={n_inter:,}, "
        f"AvgLen={n_inter/max(len(by_u),1):.2f}, RepeatRate={rep_pct:.2f}%, SameTS={same_pct:.2f}%",
        flush=True,
    )


def prepare_foursquare_tky():
    in_path = os.path.join(DS_DIR, "foursquare", "dataset_tsmc2014", "dataset_TSMC2014_TKY.txt")
    out_csv = os.path.join(DS_DIR, "foursquare_tky_5core.csv")
    t0 = time.time()
    records = []
    with open(in_path, "r", encoding="latin-1") as f:
        for rl, line in enumerate(f):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 8:
                continue
            u, it = parts[0], parts[1]
            try:
                tz_min = int(parts[6])
                dt = datetime.strptime(parts[7].strip(), "%a %b %d %H:%M:%S %z %Y")
                ts_local = dt.timestamp() + tz_min * 60.0
            except Exception:
                continue
            records.append((u, it, ts_local, rl))
    print(f"Foursquare-TKY raw loaded: {len(records):,} rows in {time.time()-t0:.1f}s")
    filt = iterative_kcore(records, k_user=10, k_item=10)
    write_csv_and_stats("Foursquare-TKY (10-core)", filt, out_csv)


def prepare_gowalla():
    in_path = os.path.join(DS_DIR, "loc-gowalla_totalCheckins.txt.gz")
    out_csv = os.path.join(DS_DIR, "gowalla_20core.csv")
    if not os.path.exists(in_path) or os.path.getsize(in_path) < 50_000_000:
        print("Gowalla gz not ready yet, skipping for now.")
        return
    t0 = time.time()
    # First pass: count item & user frequencies to prune memory-efficiently before sorting
    uc = Counter()
    ic = Counter()
    with gzip.open(in_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 5:
                continue
            uc[parts[0]] += 1
            ic[parts[4]] += 1
    # Target large-scale benchmark (~20k-28k items, >Amazon_Sports 18.3k!)
    valid_u = {u for u, c in uc.items() if c >= 25}
    valid_i = {i for i, c in ic.items() if c >= 35}
    records = []
    with gzip.open(in_path, "rt", encoding="utf-8", errors="ignore") as f:
        for rl, line in enumerate(f):
            parts = line.strip().split("\t")
            if len(parts) < 5:
                continue
            u, ts_s, it = parts[0], parts[1], parts[4]
            if u not in valid_u or it not in valid_i:
                continue
            try:
                ts = datetime.strptime(ts_s, "%Y-%m-%dT%H:%M:%SZ").timestamp()
            except Exception:
                continue
            records.append((u, it, ts, rl))
    print(f"Gowalla pre-filtered: {len(records):,} rows in {time.time()-t0:.1f}s")
    filt = iterative_kcore(records, k_user=20, k_item=25)
    write_csv_and_stats("Gowalla (20u/25i-core)", filt, out_csv)


if __name__ == "__main__":
    prepare_foursquare_tky()
    prepare_gowalla()
