"""
Offline Release Integrity Validator for v3.6.0 DMKD Package (no raw data or GPU required).
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REQUIRED_ROOT = ["README.md", "LICENSE", "CITATION.cff", "requirements.txt", ".gitignore"]
REQUIRED_JSONS = [
    "v11_closed_form_results.json",
    "v11_lmax_and_secondary_results.json",
    "v11_neural_results.json",
    "v11_flashback_results.json",
    "v12_audit_and_sensitivity_results.json",
    "v13_audit_results.json",
]


def main():
    for fn in REQUIRED_ROOT:
        assert (ROOT / fn).is_file(), f"Missing required root file: {fn}"
    assert (ROOT / "data_manifest" / "README.md").is_file()
    assert (ROOT / "tests" / "test_result_contracts.py").is_file()

    for jn in REQUIRED_JSONS:
        jp = ROOT / "results" / jn
        assert jp.is_file(), f"Missing result archive: {jp}"
        json.loads(jp.read_text(encoding="utf-8"))

    for i in range(1, 6):
        fp = ROOT / "figures" / f"Fig{i}.pdf"
        assert fp.is_file() and fp.read_bytes().startswith(b"%PDF")

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    cit = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "10.5281/zenodo.24642718" in readme and "10.5281/zenodo.24642718" in cit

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

    print(f"RELEASE VALIDATION v3.6.0 PASSED 100%! ({len(REQUIRED_JSONS)} JSONs, 5 vector PDFs, {checked} clean text files)")


if __name__ == "__main__":
    main()
