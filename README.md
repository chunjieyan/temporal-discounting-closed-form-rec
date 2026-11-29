# Online Resource 1 (ESM_1): Source Code, Archived Experimental Results, and Verification Scripts

Accompanying manuscript:
"How Should Sequential Recommenders Discount the Past? Heavy-Tailed Temporal Kernels, Repeat Consumption, and Periodicity in Closed-Form Item-Item Models"
Submitted to *User Modeling and User-Adapted Interaction (UMUAI)* by Chunjie Yan and Jingjing Fan*.

## 1. Archive Structure

- `code/` — Runnable Python scripts for temporal kernel evaluation, Mittag-Leffler spline caching, statistical tests, vector-PDF figure generation (`generate_v9_figures.py`), and pre-submission audits (`run_v8_fixes.py`, `verify_v9_consistency.py`).
- `results/` — Complete archived JSON outputs across all seven benchmarks and experimental audits (`v8_fixes_results.json` plus `e1`–`e13`, `v3`–`v7` JSON archives).
- `requirements.txt` — Python package requirements.

## 2. Software Environment

Tested on:
- Windows 11 Workstation (AMD Ryzen 7, 16 threads, NVIDIA RTX 3050 Ti 4 GB VRAM)
- Python 3.13.14, PyTorch 2.13.0+cu126, NumPy 2.4.4, SciPy 1.18.1, Matplotlib, scikit-learn

Install dependencies via:
```bash
pip install -r requirements.txt
```

## 3. Reproducing Publication Figures from Archived JSON Outputs

To regenerate all 8 publication vector PDF figures (`Fig1.pdf`–`Fig8.pdf`) directly into `./figures/` without needing raw datasets:
```bash
python code/generate_v9_figures.py
```

## 4. Re-running Model Training & Statistical Audits on Raw Datasets

1. Download the seven public benchmarks (MovieLens-1M, KuaiRec, Amazon Toys/Beauty/Sports, Foursquare-TKY, Gowalla) using the public links in the manuscript Data Availability section.
2. Place preprocessed CSVs under `./datasets/` (or set the `DATASET_ROOT` environment variable to point to your preprocessed benchmark root).
3. Run verification scripts from the root of this extracted archive:
```bash
python code/run_v8_fixes.py
python code/run_v7_fixes.py
python code/run_v6_fixes.py
python code/run_v5_fixes.py
```

All scripts use relative paths resolved from `__file__` and have zero hardcoded local author machine paths.
