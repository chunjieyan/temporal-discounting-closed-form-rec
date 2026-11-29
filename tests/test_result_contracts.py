"""
Offline Result Contract & Spline Numerical Accuracy Tests (zero raw data required).
Verifies archived JSON integrity and key numerical contracts reported in the UMUAI manuscript.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
CODE_DIR = ROOT / "code"


def load_json(name: str) -> dict:
    p = RES_DIR / name
    assert p.exists(), f"Missing archived result file: {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def test_json_contracts():
    v4p1 = load_json("v4_part1_fair_exp_results.json")
    v5 = load_json("v5_fixes_results.json")
    v6 = load_json("v6_fixes_results.json")
    v7 = load_json("v7_fixes_results.json")
    v8 = load_json("v8_fixes_results.json")

    # V4 meta check
    assert abs(v4p1["meta_checks"]["fsq_table13_weighted_exp9"] - 33.8401) < 1e-3

    # V5 L_max reconciliation & slow positional checks
    assert {"Foursquare-TKY", "Gowalla"}.issubset(v5["v5_3_lmax_fairboth_reconciled"].keys())
    assert {"Foursquare-TKY", "Gowalla"}.issubset(v5["v5_1_slow_positional_control"].keys())

    # V6 strict 90% global temporal split
    assert {"Foursquare-TKY", "Gowalla"}.issubset(v6["v6_2_global_split_cotuned_controls"].keys())

    # V7 Constant_S & widened strata
    assert abs(v7["v7_1_constant_s"]["Foursquare-TKY"]["val_best_test"]["Unmasked_NDCG10"] - 37.9833) < 1e-3
    assert abs(v7["v7_1_constant_s"]["Gowalla"]["val_best_test"]["Unmasked_NDCG10"] - 40.0193) < 1e-3
    assert {"Foursquare-TKY", "Gowalla"}.issubset(v7["v7_2_widened_train_only_strata"].keys())

    # V8 Must-Fix 1-3 & Optional 1 (ML-1M widened tau_inf)
    v8_const = v8["v8_1_constant_s_full"]
    assert abs(v8_const["Foursquare-TKY"]["test_curve"]["inf"]["Unmasked_NDCG10"] - 37.9833) < 1e-3
    assert abs(v8_const["Gowalla"]["test_curve"]["inf"]["Unmasked_NDCG10"] - 40.0193) < 1e-3
    assert all(
        cat_info["p_holm_6"] >= 0.50
        for cat_info in v8["v8_2_widened_categories"]["Foursquare-TKY"].values()
    ), "All 6 FSQ macro-categories under widened Train-Only must have p_holm_6 >= 0.50!"

    fsq_ba = v8["v8_2_beyond_accuracy"]["Foursquare-TKY"]
    gow_ba = v8["v8_2_beyond_accuracy"]["Gowalla"]
    assert abs(fsq_ba["stats_widened_ML_vs_Exp"]["ARP@10"]["p_holm"] - 0.9159) < 1e-3
    assert fsq_ba["stats_fairboth_ML_vs_Exp"]["ARP@10"]["p_holm"] < 2e-4
    assert gow_ba["stats_widened_ML_vs_Exp"]["ARP@10"]["p_holm"] < 1e-60
    assert gow_ba["stats_fairboth_ML_vs_Exp"]["ARP@10"]["p_holm"] < 1e-40

    ml1m = v8["v8_3_ml1m_widened_tau_inf"]
    assert ml1m["Constant"]["best_tau_inf"] == "6"
    assert ml1m["Pure_Exp"]["best_tau_inf"] == "6"
    assert ml1m["ML_Exact"]["best_tau_inf"] == "6"
    assert abs(ml1m["ML_Exact_minus_Constant_widened"]["abs_diff"] - 1.8462) < 1e-3
    assert ml1m["ML_Exact_minus_Constant_widened"]["p_wilcoxon"] < 1e-20
    print("[PASS] All V4-V8 JSON numerical contracts verified.")


def test_mittag_leffler_spline_optional():
    try:
        import numpy as np
        from scipy.special import erfcx
        import torch  # noqa: F401
    except ImportError as exc:
        print(f"[SKIP] Optional Mittag-Leffler spline check skipped ({exc}).")
        return

    sys.path.insert(0, str(CODE_DIR))
    from core import ExactMittagLefflerCache

    cache = ExactMittagLefflerCache()
    cache._disk_path = ""
    xs = np.array([1e-3, 1e-1, 1.0, 1e1, 1e3, 1e5], dtype=np.float64)
    approx = cache.evaluate(xs, 0.5)
    exact = erfcx(np.sqrt(xs))
    rel_err = np.max(np.abs(approx - exact) / exact)
    assert rel_err < 1e-7, f"Spline error too high at alpha=0.5: {rel_err:.3e}"
    print(f"[PASS] ExactMittagLefflerCache(alpha=0.5) max rel error = {rel_err:.3e} (< 1e-7).")


if __name__ == "__main__":
    test_json_contracts()
    test_mittag_leffler_spline_optional()
    print("ALL RESULT CONTRACT TESTS PASSED 100%!")
