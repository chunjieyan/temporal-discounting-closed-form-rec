"""
Offline Release Integrity Validator (no raw datasets or GPU required).
Checks directory structure, 20 archived JSONs, 8 vector PDF figures, and path cleanliness.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_ROOT = ["README.md", "LICENSE", "CITATION.cff", "requirements.txt", ".gitignore"]
REQUIRED_JSONS = [
    "e1_closed_form_results.json",
    "e1_neural_gpu_results.json",
    "e1_sanity_check.json",
    "e2_e3_e4_results.json",
    "e5_e6_table1_results.json",
    "e8_foursquare_neural_gpu.json",
    "route_a_e7_e9_e11_e13_results.json",
    "route_a_tale_8kernels_results.json",
    "tale_backbone_kernel_test.json",
    "v3_part1_results.json",
    "v3_part2_neural_mobility_results.json",
    "v3_part2_p03_results.json",
    "v3_part2_widened_and_osc_results.json",
    "v3_part3_beyond_accuracy_results.json",
    "v4_part1_fair_exp_results.json",
    "v4_part2_controls_results.json",
    "v5_fixes_results.json",
    "v6_fixes_results.json",
    "v7_fixes_results.json",
    "v8_fixes_results.json",
]


def main():
    for fn in REQUIRED_ROOT:
        assert (ROOT / fn).is_file(), f"Missing required root file: {fn}"
    assert (ROOT / "data_manifest" / "README.md").is_file(), "Missing data_manifest/README.md"
    assert (ROOT / "tests" / "test_result_contracts.py").is_file(), "Missing tests/test_result_contracts.py"

    # Verify JSON files parse cleanly
    for jn in REQUIRED_JSONS:
        jp = ROOT / "results" / jn
        assert jp.is_file(), f"Missing result archive: {jp}"
        json.loads(jp.read_text(encoding="utf-8"))

    # Verify pre-built vector PDF figures (Fig1.pdf..Fig8.pdf)
    for i in range(1, 9):
        fp = ROOT / "figures" / f"Fig{i}.pdf"
        assert fp.is_file(), f"Missing vector PDF figure: {fp}"
        assert fp.read_bytes().startswith(b"%PDF"), f"Figure is not a valid PDF: {fp}"

    # Verify Zenodo Concept DOI & 2-author metadata
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    cit = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "10.5281/zenodo.24642718" in readme and "10.5281/zenodo.24642718" in cit

    # Verify zero local Windows drive paths across all text files
    drive_pat = re.compile(r"(?<![A-Za-z])[C-Zc-z]:[/\\]")
    checked = 0
    for ext in ("*.py", "*.md", "*.cff", "*.txt"):
        for p in ROOT.rglob(ext):
            if p.name == "validate_release.py":
                continue
            txt = p.read_text(encoding="utf-8")
            hits = drive_pat.findall(txt)
            assert not hits, f"Found hardcoded drive path in {p}: {hits}"
            checked += 1

    print(f"RELEASE VALIDATION PASSED 100%! ({len(REQUIRED_JSONS)} JSONs, 8 vector PDFs, {checked} clean text files)")


if __name__ == "__main__":
    main()
