# How Should Sequential Recommenders Discount the Past? (v1.1.0)

[![Zenodo Concept DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.24642718-blue)](https://doi.org/10.5281/zenodo.24642718)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official source code, dataset acquisition manifest, offline JSON result contracts, singularity-free Mittag-Leffler spline evaluator, complete archived experimental outputs, and publication vector-figure reproduction scripts for the *User Modeling and User-Adapted Interaction* (UMUAI) manuscript:

> **How Should Sequential Recommenders Discount the Past? Heavy-Tailed Temporal Kernels, Repeat Consumption, and Periodicity in Closed-Form Item-Item Models**  
> Chunjie Yan and Jingjing Fan*  
> School of Information Engineering & Hebei Key Laboratory of Smart City Perception and Intelligent Computing, Hebei University of Architecture, Zhangjiakou 075000, China

- **Public GitHub repository:** https://github.com/chunjieyan/temporal-discounting-closed-form-rec
- **Zenodo all-version concept DOI:** https://doi.org/10.5281/zenodo.24642718 (resolves to the latest published version while retaining `v1.0.0` [`10.5281/zenodo.24642719`](https://doi.org/10.5281/zenodo.24642719) permanently)
- **License:** MIT License (`LICENSE`)

---

## Study Scope & Key Reproducible Audits (v1.1.0)

1. **Eight Temporal Kernels + Time-Invariant Control Across Seven Benchmarks:**
   - Evaluates `Pure_Exp` (calibrated 9-scale grid), `TALE_Clipped`, `Simple_PowerLaw`, `Stretched_Exp`, `Log_Decay`, `Multi_Exp_K4`, `Multi_Exp_K8`, fractional `ML_Exact` ($E_\alpha(-(\Delta t/\tau)^\alpha)$ via a singularity-free Stieltjes cubic spline accurate to $1.48 \times 10^{-8}$ over $[10^{-4}, 10^8]$), and time-invariant `Constant` ($\phi \equiv 1$) inside the unified single-target TALE backbone across MovieLens-1M, KuaiRec, Amazon Toys/Beauty/Sports, Foursquare-TKY, and Gowalla, alongside 14 GPU neural baselines and widened 27-configuration shape grids.
2. **Decoupled Training vs. Inference Discounting & Cognitive Repeat Controls:**
   - Separates training-side item-transition decay, leakage-free inference-side user-history decay, and co-tuned `FairBoth` regimes.
   - Reconciles matched history truncation $L_{\max} \in \{50, 100, 200\}$, widened positional `S`-regime controls (including zero-discounting `Constant_S`: $37.98$ / $40.02$ NDCG@10 on mobility, not significantly different from real-time `ML_Exact FairBoth` at $p_{\text{Holm}} = 0.905 / 0.970$ and within $0.3$–$0.6$ pp of the highest time-aware variants), MovieLens-1M widened $\tau_{\text{inf}}$ checks ($\tau_{\text{inf}}^* = 6$, $+1.85$ pp), zero-parameter `Personal-Freq`, interior `ACT-R BLA` ($d^* = 0.05$), and fused hybrids ($40.12$ / $41.14$ NDCG@10).
3. **Protocol-Dependent Subgroup, Venue-Category & Beyond-Accuracy Audits:**
   - Maps all $2{,}293$ Foursquare-TKY test targets across $121$ venue categories into 6 a priori macro-categories (`p_Holm >= 0.503` under widened windows and `>= 0.795` under `FairBoth`), audits 9-stratum subgroup differences across default `Train-Only`, widened `Train-Only`, and `FairBoth`, audits top-10 beyond-accuracy metrics (`Cov@10`, `LT@10`, `ARP@10`, `Nov@10`, `Gini@10`), and tests return-cadence user heterogeneity.
4. **Periodicity Null Models, Target-Timestamp Leakage & Global Temporal Splits:**
   - Runs day-of-week permutation nulls, seven-dataset damped-cosine ablations ($\beta^* = 0.0$ on validation), 3-seed `Flashback` ablations, $2 \times 2$ $t_{\text{now}}$ leakage $\times$ quadrature audits, $90\%$ strict Global Temporal Splits, learning-rate sweeps, and $O(|\mathcal{I}|^2)$ memory scaling benchmarks.

---

## Repository Directory Map

| Path | Scope | Contents |
| :--- | :--- | :--- |
| `code/` | Core & Experiments | Relative-path experimental pipelines (`core.py`, `v4_helpers.py`, `run_e1_*`–`run_v8_fixes.py`, `generate_v9_figures.py`, `verify_v9_consistency.py`, `dump_manuscript_tables.py`, `print_summary.py`) |
| `results/` | Archived Outputs | All 20 complete archived JSON experiment records across Tables 1–22 (`e1_*`–`v8_fixes_results.json`) |
| `figures/` | Publication Figures | All 8 pre-built, 1-to-1 manuscript vector PDF figures (`Fig1.pdf`–`Fig8.pdf`) |
| `data_manifest/` | Dataset Provenance | Public download sources, core-filtering rules, and local path schema for all 7 benchmarks (`README.md`) |
| `tests/` | Offline Verification | Zero-raw-data JSON contract & Mittag-Leffler spline accuracy tests (`test_result_contracts.py`) |
| `tools/` | Release Integrity | Offline release structure, figure presence, and path-sanitization validator (`validate_release.py`) |
| `CITATION.cff`, `LICENSE`, `requirements.txt` | Metadata | CFF v1.2.0 citation metadata (linked to Zenodo Concept DOI `10.5281/zenodo.24642718`), MIT License, and Python requirements |

> **Data Policy:** Raw public interaction logs are not redistributed due to dataset provider licenses. Acquire all seven public benchmarks from their official hosts documented in [`data_manifest/README.md`](data_manifest/README.md) (`MovieLens-1M`, `KuaiRec` Zenodo `10.5281/zenodo.18164998`, `Amazon` 2014 subsets, `Foursquare-TKY`, and `Gowalla`).

---

## Quick Verification Commands

### 1. Offline Release Integrity & Numerical Contract Checks (CPU only, no raw data required)
```bash
python tools/validate_release.py
python tests/test_result_contracts.py
```

### 2. Rebuild All 8 Publication Vector PDF Figures (CPU only, no raw data required)
```bash
pip install -r requirements.txt
python code/generate_v9_figures.py
```

### 3. Re-run Experiment & Audit Suites on Raw Benchmarks
Configure preprocessed CSVs under `./datasets/` or set `DATASET_ROOT=/path/to/datasets` (see [`data_manifest/README.md`](data_manifest/README.md)), then run from the repository root:
```bash
python code/run_v8_fixes.py
python code/run_v7_fixes.py
python code/run_v6_fixes.py
python code/run_v5_fixes.py
```

---

## Environment
- **Tested Hardware:** AMD Ryzen 7 (16 threads), NVIDIA GeForce RTX 3050 Ti (4 GB VRAM), Windows 11
- **Software Stack:** Python 3.13.14, PyTorch 2.13.0+cu126, NumPy 2.4.4, SciPy 1.18.1, Matplotlib, pandas, scikit-learn
