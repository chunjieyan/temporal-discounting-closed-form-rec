"""
Offline Result Contract & Mittag-Leffler Spline Accuracy Tests (v3.6.0 DMKD Release).
Verifies ALL 6 archived JSON contracts including Positional-Only relative TOST equivalence contracts.
"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
CODE_DIR = ROOT / "code"


def load_json(name: str) -> dict:
    p = RES_DIR / name
    assert p.exists(), f"Missing archived result file: {p}"
    return json.loads(p.read_text(encoding="utf-8"))


def test_dmkd_json_contracts():
    cf = load_json("v11_closed_form_results.json")
    ls = load_json("v11_lmax_and_secondary_results.json")
    nn = load_json("v11_neural_results.json")
    fb = load_json("v11_flashback_results.json")
    v12 = load_json("v12_audit_and_sensitivity_results.json")
    v13 = load_json("v13_audit_results.json")

    expected_ds = [
        "MovieLens-1M", "KuaiRec", "Amazon_Toys", "Amazon_Beauty",
        "Amazon_Sports", "Foursquare-TKY", "Gowalla",
    ]
    for sp in ["GTS_90", "GTS_85", "GTS_80", "LOO"]:
        assert sp in cf["splits"]
        for ds in expected_ds:
            assert ds in cf["splits"][sp]

    for ds in expected_ds:
        st_tr = cf["splits"]["GTS_90"][ds]["stats"]["train_only"]["ML_Exact_vs_Pure_Exp"]
        st_bo = cf["splits"]["GTS_90"][ds]["stats"]["both"]["ML_Exact_vs_Pure_Exp"]
        assert abs(st_tr["abs_diff"]) < 0.20 and abs(st_bo["abs_diff"]) < 0.20
        for L in ["20", "50", "200", "Full"]:
            assert L in ls["lmax"][ds]["by_Lmax"]
        for tgt in ["First", "Last", "Successive"]:
            assert tgt in v12["n1_multi_target"][ds]
        e = v12["n7_shapley_decomposition"][ds]["Pure_Exp"]
        s0 = e["v11_step0_loo_all"]
        s1 = e["v11_step1_loo_cohort"]
        f8 = e["factorial_8"]
        s2 = e["shapley_2factor_all_users"]
        closed = s0 + (s1 - s0) + (f8["G0_L0_K1"] - s1) + s2["target_gap_shift"] + s2["future_train_leakage"]
        assert abs(closed - f8["G1_L1_K1"]) < 1e-3, f"Additive partition mismatch on {ds}"
        assert ds in v13["b3_lag_quantiles"]

    assert v12["n1_multi_target"]["Foursquare-TKY"]["Successive"]["stats"]["pos_only_vs_Both_ML"]["equiv_rel_2pct"] is True
    for tgt in ["First", "Last", "Successive"]:
        assert v12["n1_multi_target"]["Gowalla"][tgt]["stats"]["pos_only_vs_Both_ML"]["equiv_rel_2pct"] is True
    assert v12["n1_multi_target"]["MovieLens-1M"]["Successive"]["stats"]["pos_only_vs_Both_ML"]["equiv_rel_5pct"] is True
    assert v12["n1_multi_target"]["MovieLens-1M"]["Last"]["stats"]["pos_only_vs_Both_ML"]["equiv_rel_5pct"] is False
    assert v12["n1_multi_target"]["Foursquare-TKY"]["Successive"]["gap_buckets_both"][">30d"]["n"] == 137

    for ds in ["MovieLens-1M", "Amazon_Toys", "Amazon_Beauty", "Amazon_Sports"]:
        for k in ["orig", "item_id_asc", "rand_101", "rand_202", "rand_303"]:
            assert k in v13["a3b_successive_tie_sensitivity"][ds]["by_order"]
    assert v13["b4_kuairec_temporal_profile"]["pct_users_at_40_cap"] > 95.0

    gow_arp = v12["n9_n10_diagnostics"]["Gowalla"]["mobility_arp_diagnostic"]
    assert gow_arp["ARP_all"]["ML_plus_ACTR"] < gow_arp["ARP_all"]["ML"] < gow_arp["ARP_all"]["ACT_R"]
    for ds in expected_ds:
        for mn in ["SASRec", "TiSASRec", "TiM4Rec", "FuXi-gamma"]:
            assert len(nn["datasets"][ds]["models"][mn]["per_seed"]) == 3
    for ds in ["Foursquare-TKY", "Gowalla"]:
        for vn in ["Flashback_TimeOnly", "Flashback_NoCosine", "Flashback_Full"]:
            assert len(fb["datasets"][ds][vn]["per_seed"]) == 3

    print("[PASS] All DMKD closed-form, Pos-Only TOST, multi-target, gap-bucket, additive, tie, neural, and Flashback contracts verified.")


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

    with tempfile.TemporaryDirectory() as tmpd:
        cache = ExactMittagLefflerCache()
        cache._disk_path = str(Path(tmpd) / "ml_spline_check.npz")
        xs = np.array([1e-3, 1e-1, 1.0, 1e1, 1e3, 1e5], dtype=np.float64)
        approx = cache.evaluate(xs, 0.5)
    exact = erfcx(np.sqrt(xs))
    rel_err = np.max(np.abs(approx - exact) / exact)
    assert rel_err < 1e-7, f"Spline error too high at alpha=0.5: {rel_err:.3e}"
    print(f"[PASS] ExactMittagLefflerCache(alpha=0.5) max rel error = {rel_err:.3e} (< 1e-7).")


if __name__ == "__main__":
    test_dmkd_json_contracts()
    test_mittag_leffler_spline_optional()
    print("ALL DMKD RESULT CONTRACT TESTS PASSED 100%!")
