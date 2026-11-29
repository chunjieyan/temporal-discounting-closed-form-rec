# Dataset Acquisition Manifest (`data_manifest/`)

To respect third-party dataset redistribution licenses, raw interaction CSV files are **not** bundled inside this repository. Complete archived model outputs required to verify manuscript statistics and regenerate all eight vector PDF figures (`figures/Fig1.pdf`–`Fig8.pdf`) are preserved under `results/`.

## 1. Public Benchmark Sources & Provenance

| Benchmark | Domain | Timestamp Granularity | Evaluation Modes | Filtering | Public Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MovieLens-1M** | Movie ratings | Second-level batch ratings | Masked (M) | 5-core | https://grouplens.org/datasets/movielens/1m/ |
| **KuaiRec** | Short videos | Second-level watch logs | Masked (M) & Unmasked (U) | 5-core | https://doi.org/10.5281/zenodo.18164998 |
| **Amazon Toys** | E-commerce reviews | Calendar-day (`Delta t = 0` ties ~48%) | Masked (M) | 5-core | https://mcauleylab.ucsd.edu/public_datasets/data/amazon/links.html |
| **Amazon Beauty** | E-commerce reviews | Calendar-day (`Delta t = 0` ties ~45%) | Masked (M) | 5-core | https://mcauleylab.ucsd.edu/public_datasets/data/amazon/links.html |
| **Amazon Sports** | E-commerce reviews | Calendar-day (`Delta t = 0` ties ~44%) | Masked (M) | 5-core | https://mcauleylab.ucsd.edu/public_datasets/data/amazon/links.html |
| **Foursquare-TKY** | Urban POI check-ins | Second-level (`<0.15%` ties) | Unmasked (U) & Masked (M) | 10-core + venue categories | https://sites.google.com/site/yangdingqi/home/foursquare-dataset |
| **Gowalla** | Urban POI check-ins | Second-level (`<0.15%` ties) | Unmasked (U) & Masked (M) | 20-core | https://snap.stanford.edu/data/loc-gowalla.html |

## 2. Expected Local File Layout (`DATASET_ROOT`)

`code/core.py` resolves all dataset paths cleanly via environment variable `DATASET_ROOT` (defaulting to `./datasets/` relative to the repository root):

```text
${DATASET_ROOT}/
├── MovieLens-1M/interactions_5core.csv
├── KuaiRec/kuairec_big_5core.csv
├── Amazon_Toys/interactions.csv
├── Amazon_Beauty/interactions_5core.csv
├── Amazon_Sports/interactions.csv
├── foursquare_tky_5core.csv
└── gowalla_20core.csv
```

When re-running full urban mobility preparations from raw check-in downloads (`Foursquare-TKY` / `Gowalla`), see `code/prepare_e8_datasets.py`. All preprocessing, leave-one-out splitting, and $90\%$ strict Global Temporal Splitting enforce chronological ordering without target-timestamp (`t_now`) leakage.
