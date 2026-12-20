# When Does Kernel Shape Matter? (v3.6.0 — DMKD Reproducibility Package)

[![Zenodo Concept DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.24642718-blue)](https://doi.org/10.5281/zenodo.24642718)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official source code, dataset acquisition manifest, offline JSON result contracts, singularity-free 500-node cubic-spline Mittag-Leffler evaluator (< 1e-7 max relative error), complete causal GTS (First/Last/Successive), Lmax, four-term additive decomposition (with two-factor Shapley allocation), First & Successive same-timestamp tie-breaking, validation-selection noise, temporal-validated neural, and Flashback JSON archives, and vector-figure scripts for:

> **When Does Kernel Shape Matter? Memory Horizon, Target Protocol, and Temporal Discounting in Closed-Form Sequential Recommenders**  
> Chunjie Yan and Jingjing Fan*  
> School of Information Engineering & Hebei Key Laboratory of Smart City Perception and Intelligent Computing, Hebei University of Architecture, Zhangjiakou 075000, China

- **GitHub:** https://github.com/chunjieyan/temporal-discounting-closed-form-rec
- **Zenodo Concept DOI:** https://doi.org/10.5281/zenodo.24642718

## Quick Offline Verification (No Raw Data Required)
```bash
python tools/validate_release.py
python tests/test_result_contracts.py
python code/generate_v14_figures.py --res_dir results --out_dir figures
```
