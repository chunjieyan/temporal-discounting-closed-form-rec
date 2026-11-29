r"""
Automated V9 Pre-Submission Audit Script (relative-path safe for standalone & ESM_1.zip):
  1. Pure ASCII, no lineno, symmetric A4 22mm single-sided geometry, no redundant clearpages
  2. Two authors only (Chunjie Yan, Jingjing Fan*)
  3. 70/70 BibTeX keys cited cleanly + verified 2026 refs (Tran2026PISA pages = 1--24)
  4. All labels & refs match, all 8 vector PDF figures align 1-to-1 (Fig1.pdf..Fig8.pdf = PDF Fig 1..8)
  5. Balanced LaTeX environments & 0 tabular column mismatches across ALL tabular blocks
  6. Abstract in [150, 230] words, zero \cite, <= 14 numeric tokens, zero \texttt{}
  7. Zero \texttt{..._...} underscore code names in Abstract, Introduction, and Conclusion
  8. Zero forbidden / outdated V4..V8 phrases & JSON cross-checks against v4..v8 archives
"""
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
TEX_DIR = BASE / "v9_umuai_manuscript"
TEX_PATH = TEX_DIR / "main.tex"
BIB_PATH = TEX_DIR / "references.bib"
RES_DIR = HERE / "results"


def main():
    if not TEX_PATH.exists():
        raise FileNotFoundError(f"Missing manuscript: {TEX_PATH}")
    tex = TEX_PATH.read_text(encoding="utf-8")
    bib = BIB_PATH.read_text(encoding="utf-8")

    # 1. Encoding, Layout & Two-Author checks
    non_ascii = [ch for ch in tex if ord(ch) > 127]
    assert len(non_ascii) == 0, f"Found non-ASCII chars: {non_ascii[:10]}"
    assert "`" not in tex, "Found stray Markdown backtick in main.tex!"
    assert "lineno" not in tex.splitlines()[3], "Found lineno option!"
    assert "twoside=false,left=22mm,right=22mm,top=22mm,bottom=22mm" in tex, "Missing symmetric 22mm A4 geometry!"
    assert "\\setlength{\\@fpsep}" in tex, "Missing compact float-page \\@fpsep fix!"
    assert "\\clearpage" not in tex, "Found leftover \\clearpage!"
    assert "[tbp]" not in tex, "Found bare [tbp] float placement!"

    authors = re.findall(r"\\author\*?\[", tex)
    assert len(authors) == 2, f"Expected exactly 2 authors, got {len(authors)}"
    assert "Chunjie" in tex and "Jingjing" in tex, "Missing expected authors!"
    assert "pdfauthor={Chunjie Yan, Jingjing Fan}" in tex, "Missing 2-author pdfauthor metadata!"
    assert "Both authors read and approved the final manuscript." in tex, "Author contributions not updated for 2 authors!"

    # 2. Forbidden / revision-history / outdated phrases (V4..V9)
    forbidden = [
        ("replace with permanent", "Editorial placeholder in Code availability"),
        ("prepared as a self-contained", "Unpublished-sounding Code availability phrase"),
        ("no contradiction", "Rebuttal-like phrase"),
        ("Rather than claiming", "Rebuttal-like phrase"),
        ("resolves the apparent contradiction cleanly", "Rebuttal-like phrase"),
        ("unambiguous", "Overstrong word"),
        ("decisively", "Overstrong word"),
        ("Remarkably", "Overstrong word"),
        ("2,293 ground-truth Foursquare-TKY venue categories", "Erroneous count wording"),
        ("trough of a", "Unsupported off-phase trough claim"),
        ("21\\text{ h} or 28\\text{ h}", "Unsupported off-phase claim"),
        ("drift even a few hours", "Unsupported off-phase drift claim"),
        ("algebraically identical", "Overstated Flashback identity claim"),
        ("prior d", "Revision history leftover"),
        ("for compatibility", "Revision history leftover"),
        ("now including", "Revision history leftover"),
        ("now evaluating", "Revision history leftover"),
        ("resolves an apparent puzzle", "Revision history leftover"),
        ("Resolving the Both", "Revision history leftover"),
        ("should be avoided", "Over-prescriptive wording"),
        ("0.07--0.47", "Misleading Transformer gap lower bound"),
        ("0.07\\text{--}0.47", "Misleading Transformer gap lower bound"),
        ("18.1%", "Residual dual-branch percentage"),
        ("18.1\\%", "Residual dual-branch percentage"),
        ("400.05", "Old V4 d=0.1 Gowalla hybrid ARP"),
        ("Prior boundary", "Revision history text"),
        ("succeed for RNN", "Residual Flashback wording"),
        ("Dual-timescale", "Residual narrative wording"),
        ("dual-timescale", "Residual narrative wording"),
        ("Verify the latest draft", "Removed AI disclosure placeholder comment"),
        ("Bo/Inf/Inf/Inf", "Inconsistent Table 10 vs Table 21 Val Sel."),
        ("5.515", "Cross-regime global split Exp9 comparison"),
        ("6.071", "Cross-regime global split Exp9 comparison"),
        ("reproduces real-time \\texttt{FairBoth}", "Overstated Gowalla slow positional claim"),
        ("+5.8\\% to +25.5\\%", "Unqualified mobility Constant interval"),
        ("+5.8% to +25.5%", "Unqualified mobility Constant interval"),
        ("+3.4$ to $+4.9$ pp", "Wrong Global-Split real-time uplift interval"),
        ("prefer zero-overhead \\texttt{Log\\_Decay}", "Outdated LOO-only Log_Decay recommendation"),
        ("Where Heavy-Tailed Kernels Win", "Outdated Section 5.6 title"),
        ("vanish once inference horizons widen", "Imprecise 'vanish' wording"),
        ("within $0.15$", "Outdated V7 0.15--0.24 bound"),
        ("0.15\\text{--}0.24", "Outdated V7 0.15--0.24 bound"),
        ("statistically matching", "Overstated equivalence wording"),
        ("three critical", "Wrong bullet count before 4 findings"),
        ("fig:diag_v4", "Old unsplit Fig2 label"),
        ("37.33 \\to 37.65", "Erroneous Wid. Tr weighted NDCG in Table 15"),
        # V9-specific forbidden regressions from V8 review
        ("0.3$ pp or less", "V8 Optional 1 semantic duplication in Abstract"),
        ("change sign across protocols", "V8 Optional 2 imprecise phrasing in Abstract"),
        ("horizon-matched", "V8 Fix 2 outdated label in Conclusion"),
        ("time-gap, and popularity-bias differences arise strictly", "V8 Fix 1 conflated Conclusion item 3"),
    ]
    for pat, msg in forbidden:
        assert pat not in tex, f"Forbidden pattern ({msg}): {pat}"
    assert re.search(r"\bproves\b", tex) is None, "Overstrong word 'proves' found!"
    assert re.search(r"\bpreviously\b(?! visited| encountered| anonymized| published| seen)", tex, re.I) is None, (
        "Revision-history word 'previously' found outside neutral contexts!"
    )

    t15_start = tex.find(r"\label{tab:p12_fsq_cat}")
    t16_end = tex.find(r"\subsection{Protocol Robustness")
    t15_t16_block = tex[t15_start - 800 : t16_end]
    assert "\\tau_{\\text{inf}}=\\infty" not in t15_t16_block and "\\tau_{\\text{inf}} = \\infty" not in t15_t16_block, (
        "Wid. Tr in Table 15/16 must state tau_inf*=50/100 (FSQ) and 10 (Gowalla), not infty!"
    )

    # 3. Citations vs BibTeX
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cite_keys = set()
    for m in re.finditer(r"\\cite[a-z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", tex):
        for k in m.group(1).split(","):
            cite_keys.add(k.strip())
    assert cite_keys == bib_keys, f"Cite mismatch! missing={cite_keys - bib_keys}, unused={bib_keys - cite_keys}"
    assert "pages     = {1--24}" in bib, "Tran2026PISA pages not updated to 1--24!"

    # 4. Labels vs Refs
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex))
    assert not (refs - labels), f"Missing labels: {refs - labels}"
    for req_lbl in (
        "app:catmap", "tab:v5_slow_pos", "tab:supp_val_decouple",
        "fig:calib_actr", "fig:horizon_ctrl", "fig:tale_kernels", "fig:shape_sens",
    ):
        assert req_lbl in labels, f"Missing required label {req_lbl}!"

    # 5. Vector PDF Figures (strictly aligned 1-to-1 with PDF Figure 1..8)
    figs = re.findall(r"\\includegraphics\[([^\]]+)\]\{([^}]+)\}", tex)
    assert len(figs) == 8, f"Expected 8 figures, got {len(figs)}: {figs}"
    expected_figs = [f"Fig{i}.pdf" for i in range(1, 9)]
    assert [fn for _, fn in figs] == expected_figs, (
        f"Figure filenames must align 1-to-1 with PDF Figure 1..8, got {[fn for _, fn in figs]}"
    )
    assert "trim=" not in tex or "Fig1.pdf" not in tex.split("trim=")[1].splitlines()[0], "Fig1.pdf must be pre-cropped!"
    for _, fn in figs:
        fp = TEX_DIR / fn
        assert fp.exists(), f"Missing vector figure file: {fp}"
        assert fp.read_bytes().startswith(b"%PDF"), f"Non-PDF vector figure: {fn}"

    # 6. Environments & tabular column counts
    begins = Counter(re.findall(r"\\begin\{([^}]+)\}", tex))
    ends = Counter(re.findall(r"\\end\{([^}]+)\}", tex))
    diff = {k: begins[k] - ends[k] for k in set(begins) | set(ends) if begins[k] != ends[k]}
    assert not diff, f"Unbalanced environments: {diff}"

    def extract_braced(s, pos):
        assert s[pos] == "{", f"Expected '{{' at {pos}"
        depth = 0
        start = pos + 1
        i = pos
        while i < len(s):
            if s[i] == "{" and (i == 0 or s[i - 1] != "\\"):
                depth += 1
            elif s[i] == "}" and (i == 0 or s[i - 1] != "\\"):
                depth -= 1
                if depth == 0:
                    return s[start:i], i + 1
            i += 1
        raise ValueError("Unbalanced braces in tabular spec")

    def count_cols(spec):
        out = []
        i = 0
        while i < len(spec):
            ch = spec[i]
            if ch in "@><!":
                i += 1
                if i < len(spec) and spec[i] == "{":
                    _, i = extract_braced(spec, i)
                continue
            if ch in "pmb":
                out.append(ch)
                i += 1
                if i < len(spec) and spec[i] == "{":
                    _, i = extract_braced(spec, i)
                continue
            if ch in "lcr":
                out.append(ch)
            i += 1
        return len(out)

    bad_tabs = []
    n_tabs = 0
    for idx, m in enumerate(re.finditer(r"\\begin\{tabular\}", tex), 1):
        n_tabs += 1
        spec, body_start = extract_braced(tex, m.end())
        body_end = tex.find(r"\end{tabular}", body_start)
        assert body_end != -1, f"Missing \\end{{tabular}} for table {idx}"
        body = tex[body_start:body_end]
        ncols = count_cols(spec)
        for r_i, row in enumerate(body.split(r"\\")):
            r = re.sub(
                r"\\(toprule|midrule|bottomrule|cmidrule(?:\([^)]*\))?\{[^}]*\}|addlinespace(?:\[[^\]]*\])?)",
                "",
                row.strip(),
            ).strip()
            if not r:
                continue
            cells = re.split(r"(?<!\\)&", r)
            tot = sum(
                int(re.search(r"\\multicolumn\{(\d+)\}", c).group(1))
                if re.search(r"\\multicolumn\{(\d+)\}", c)
                else 1
                for c in cells
            )
            if tot != ncols:
                bad_tabs.append((idx, r_i, tot, ncols, r[:60]))
    assert not bad_tabs, f"Tabular column mismatches: {bad_tabs[:3]}"

    # 7. Abstract & Section Code-Identifier Hygiene checks
    m_abs = re.search(r"\\abstract\{(.*?)\}\s*\n\\keywords", tex, re.S)
    assert m_abs is not None
    abs_txt = m_abs.group(1)
    assert "\\cite" not in abs_txt, "Abstract contains \\cite!"
    assert "\\texttt{" not in abs_txt, "Abstract contains internal \\texttt{...} identifier!"
    assert "L_{\\max}" not in abs_txt, "Abstract contains undefined symbol L_{\\max}!"
    assert "under leave-one-out evaluation" in abs_txt, "Abstract missing leave-one-out qualifier!"
    abs_words = len(abs_txt.split())
    assert 150 <= abs_words <= 230, f"Abstract word count {abs_words} outside [150, 230]!"
    abs_nums = re.findall(r"\d+(?:\.\d+)?", abs_txt)
    assert len(abs_nums) <= 14, f"Abstract numeric token count {len(abs_nums)} > 14: {abs_nums}"

    m_intro = re.search(r"\\begin\{itemize\}(.*?)\\end\{itemize\}", tex[tex.find(r"\section{Introduction}"):tex.find(r"\section{Related Work}")], re.S)
    assert m_intro is not None
    bad_intro_codes = re.findall(r"\\texttt\{[^}]*_[^}]*\}", m_intro.group(1))
    assert not bad_intro_codes, f"Intro bullets still contain underscore code identifiers: {bad_intro_codes}"

    concl_sec = tex[tex.find(r"\section{Conclusion}"):tex.find(r"\section*{Supplementary Information}")]
    bad_concl_codes = re.findall(r"\\texttt\{[^}]*_[^}]*\}", concl_sec)
    assert not bad_concl_codes, f"Conclusion still contains underscore code identifiers: {bad_concl_codes}"

    # 8. Cross-check JSON alignment (V4..V8) + V9 specific checks
    v4p1 = json.loads((RES_DIR / "v4_part1_fair_exp_results.json").read_text(encoding="utf-8"))
    v5 = json.loads((RES_DIR / "v5_fixes_results.json").read_text(encoding="utf-8"))
    v6 = json.loads((RES_DIR / "v6_fixes_results.json").read_text(encoding="utf-8"))
    v7 = json.loads((RES_DIR / "v7_fixes_results.json").read_text(encoding="utf-8"))
    v8 = json.loads((RES_DIR / "v8_fixes_results.json").read_text(encoding="utf-8"))

    assert abs(v4p1["meta_checks"]["fsq_table13_weighted_exp9"] - 33.8401) < 1e-3
    assert {"Foursquare-TKY", "Gowalla"}.issubset(set(v5["v5_3_lmax_fairboth_reconciled"].keys()))
    assert {"Foursquare-TKY", "Gowalla"}.issubset(set(v6["v6_2_global_split_cotuned_controls"].keys()))
    assert {"Foursquare-TKY", "Gowalla"}.issubset(set(v7["v7_1_constant_s"].keys()))
    assert {"Foursquare-TKY", "Gowalla"}.issubset(set(v7["v7_2_widened_train_only_strata"].keys()))
    assert {"Foursquare-TKY", "Gowalla"}.issubset(set(v8["v8_1_constant_s_full"].keys()))
    assert "Foursquare-TKY" in v8["v8_2_widened_categories"]
    assert {"Foursquare-TKY", "Gowalla"}.issubset(set(v8["v8_2_beyond_accuracy"].keys()))
    assert v8["v8_3_ml1m_widened_tau_inf"]["Constant"]["best_tau_inf"] == "6"

    for req_val in [
        "37.98", "40.02",
        "0.905 / 0.970",
        "8.53 \\times 10^{-4}",
        ".915 / .465 / .277 / .226",
        ".482 / .024 / .970 / .047",
        "37.05 \\to 37.36",
        "+0.14$ ($1.00$)", "+0.33$ ($1.00$)", "+0.96$ ($.503$)",
        "1839.68", "1809.84", "1546.59", "1518.77",
        "454.98", "466.66", "389.74", "404.98",
        "1.04 \\times 10^{-4}", "2.68 \\times 10^{-72}", "3.04 \\times 10^{-46}",
        "7.99 \\times 10^{-22}",
        "Astra~6.2",
        "Python 3.13.14, PyTorch 2.13.0+cu126, NumPy 2.4.4, and SciPy 1.18.1",
    ]:
        assert req_val in tex, f"Missing required V9 token {req_val!r} in main.tex!"

    print("V9 AUDIT PASSED 100%!")
    print(f"  Citations      : {len(cite_keys)}/{len(bib_keys)}")
    print(f"  Labels/Refs    : {len(labels)}/{len(refs)}")
    print(f"  Figures        : {len(figs)} (1-to-1 vector PDF Fig1..Fig8)")
    print(f"  Tabular blocks : {n_tabs} (0 column mismatches)")
    print(f"  Abstract       : {abs_words} words, {len(abs_nums)} numeric tokens (<=14), no \\cite, no \\texttt")
    print(f"  Non-ASCII      : {len(non_ascii)}")


if __name__ == "__main__":
    main()
