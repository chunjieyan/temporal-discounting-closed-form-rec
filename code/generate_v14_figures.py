"""
Generate V14 Publication Vector Figures (Fig1.pdf..Fig5.pdf) + 300-DPI Standalone PNGs
for Data Mining and Knowledge Discovery (DMKD, Springer Nature).

Key V13 upgrades over V12:
  - Fig 1(b): Adds explicit 'Param. Re-tuning (f001 - S1)' bar so all 4 bars sum to EXACT
              GTS_90 - LOO (0.00 pp closure on 7/7 datasets; A2), with Cold Turnover shown
              as a hatched subcomponent inside Future Leakage (never double-counted).
  - Fig 2(a): Primary relative TOST tags (+/-2%, +/-5%, Fail Rel., Inc., Deg., Dup.) matching A5.
  - Fig 2(b): Adds hollow marker overlay for randomized-tie Successive means on the 4 high-tie
              benchmarks (A3b) alongside First, Last, and Successive Both CIs.
  - Fig 3 & Fig 5: Narrowed canvases (9.1-9.4 in) and larger font sizes across all panels (B9)
              for >=6.6-8.0 pt legibility at 6.38 in journal textwidth.
  - Fig 5(b): Uses periodic amplitude symbol \rho (Fix \rho=0.25 vs Tuned \rho^*) eliminating
              symbol clash with causal trend exponent \beta (B6).
  - Exports both vector PDF and 300-DPI standalone PNGs for journal submission.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
    "grid.color": "#D4D4D4",
    "grid.linestyle": "--",
    "grid.linewidth": 0.55,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

DS_KEYS = [
    "MovieLens-1M", "KuaiRec", "Amazon_Toys", "Amazon_Beauty",
    "Amazon_Sports", "Foursquare-TKY", "Gowalla",
]
DS_LABELS = {
    "MovieLens-1M": "ML-1M (M)",
    "KuaiRec": "KuaiRec (M)",
    "Amazon_Toys": "Toys (M)",
    "Amazon_Beauty": "Beauty (M)",
    "Amazon_Sports": "Sports (M)",
    "Foursquare-TKY": "FSQ-TKY (U)",
    "Gowalla": "Gowalla (U)",
}
DS_SHORT = {
    "MovieLens-1M": "ML-1M",
    "KuaiRec": "KuaiRec",
    "Amazon_Toys": "Toys",
    "Amazon_Beauty": "Beauty",
    "Amazon_Sports": "Sports",
    "Foursquare-TKY": "FSQ-TKY",
    "Gowalla": "Gowalla",
}


def resolve_dirs(res_arg, out_arg, png_arg):
    here = Path(__file__).resolve().parent
    base = here.parent
    res_dir = Path(res_arg) if res_arg else (here / "results")
    if not res_dir.exists() and (base / "results").exists():
        res_dir = base / "results"
    out_dir = Path(out_arg) if out_arg else (base / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    png_dir = Path(png_arg) if png_arg else None
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)
    return res_dir, out_dir, png_dir


def save_outputs(fig, name, out_dir, png_dir):
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight", pad_inches=0.06)
    if png_dir is not None:
        fig.savefig(png_dir / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def draw_fig1(v12, out_dir, png_dir):
    """Fig 1: (a) LOO vs GTS_90 First & Successive + (b) Exact Closed 4-Term Shapley Attribution."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.15), gridspec_kw={"width_ratios": [1.0, 1.24]})

    x = np.arange(len(DS_KEYS))
    w = 0.255
    loo_v = [v12["n7_shapley_decomposition"][k]["Pure_Exp"]["v11_step0_loo_all"] for k in DS_KEYS]
    f_v = [v12["n1_multi_target"][k]["First"]["train_only"]["Pure_Exp"]["NDCG@10"] for k in DS_KEYS]
    s_v = [v12["n1_multi_target"][k]["Successive"]["train_only"]["Pure_Exp"]["NDCG@10"] for k in DS_KEYS]

    ax1.bar(x - w, loo_v, width=w, color="#94A3B8", edgecolor="#334155", lw=0.7, label="Legacy LOO")
    ax1.bar(x, f_v, width=w, color="#2563EB", edgecolor="#1E3A8A", lw=0.7, label=r"$\mathrm{GTS}_{90}$ First")
    ax1.bar(x + w, s_v, width=w, color="#0D9488", edgecolor="#115E59", lw=0.7, label=r"$\mathrm{GTS}_{90}$ Successive")

    for i in range(len(DS_KEYS)):
        ax1.text(x[i] - w, loo_v[i] + 0.9, f"{loo_v[i]:.1f}", ha="center", va="bottom", rotation=90, fontsize=8.4, color="#334155")
        ax1.text(x[i], f_v[i] + 0.9, f"{f_v[i]:.1f}", ha="center", va="bottom", rotation=90, fontsize=8.4, color="#1E3A8A", fontweight="bold")
        ax1.text(x[i] + w, s_v[i] + 0.9, f"{s_v[i]:.1f}", ha="center", va="bottom", rotation=90, fontsize=8.4, color="#115E59")

    ax1.set_xticks(x)
    ax1.set_xticklabels([DS_SHORT[k] for k in DS_KEYS], fontsize=9.3, rotation=16, ha="right")
    ax1.tick_params(axis="y", labelsize=9.3)
    ax1.set_ylabel("Exp Cal-Tr/Pos-Inf NDCG@10 (%)", fontsize=10.0)
    ax1.set_ylim(0, 54.0)
    ax1.set_title(r"(a) LOO vs. $\mathrm{GTS}_{90}$ First & Successive", fontsize=11.0, fontweight="bold", pad=8)
    ax1.grid(True, axis="y", alpha=0.55)
    ax1.legend(fontsize=8.6, loc="upper left", frameon=True, framealpha=0.95)

    # Panel (b): Exact 4-Term Closed Decomposition (Cohort + ParamRetune + Shapley Gap + Shapley FutLeak = GTS90 - LOO)
    y = np.arange(len(DS_KEYS))
    h = 0.19
    coh, prm, gap, leak, cold = [], [], [], [], []
    for k in DS_KEYS:
        e = v12["n7_shapley_decomposition"][k]["Pure_Exp"]
        s0 = e["v11_step0_loo_all"]
        s1 = e["v11_step1_loo_cohort"]
        f001 = e["factorial_8"]["G0_L0_K1"]
        sh = e["shapley_2factor_all_users"]
        coh.append(s1 - s0)
        prm.append(f001 - s1)
        gap.append(sh["target_gap_shift"])
        leak.append(sh["future_train_leakage"])
        cold.append(sh["causal_cold_turnover_subcomponent"])

    ax2.axvline(0.0, color="#111111", lw=1.0)
    ax2.barh(y - 1.5 * h, coh, height=h, color="#7C3AED", edgecolor="#4C1D95", lw=0.6, label="1. User Cohort")
    ax2.barh(y - 0.5 * h, prm, height=h, color="#F59E0B", edgecolor="#92400E", lw=0.6, label="2. Param. Re-tune")
    ax2.barh(y + 0.5 * h, gap, height=h, color="#DC2626", edgecolor="#7F1D1D", lw=0.6, label="3. Target-Gap")
    ax2.barh(y + 1.5 * h, leak, height=h, color="#0D9488", edgecolor="#115E59", lw=0.6, label="4. Future Leak")
    # Overlay hatched Cold Turnover subcomponent strictly INSIDE Future Leak bar (no double-counting!)
    ax2.barh(y + 1.5 * h, cold, height=h * 0.85, color="none", edgecolor="#FDE68A", hatch="////", lw=0.5, label="   (incl. Cold)")

    for i in range(len(DS_KEYS)):
        if abs(coh[i]) >= 1.4:
            off = -0.22 if coh[i] < 0 else 0.22
            ha = "right" if coh[i] < 0 else "left"
            ax2.text(coh[i] + off, y[i] - 1.5 * h, f"{coh[i]:+.2f}", va="center", ha=ha, fontsize=8.3, color="#4C1D95")
        if abs(prm[i]) >= 1.2:
            ax2.text(prm[i] - 0.22, y[i] - 0.5 * h, f"{prm[i]:+.2f}", va="center", ha="right", fontsize=8.1, color="#92400E")
        if abs(gap[i]) >= 1.2:
            off = -0.22 if gap[i] < 0 else 0.22
            ha = "right" if gap[i] < 0 else "left"
            dy_g = -0.04 if i == 3 else 0.0
            ax2.text(gap[i] + off, y[i] + 0.5 * h + dy_g, f"{gap[i]:+.2f}", va="center", ha=ha, fontsize=8.3, color="#7F1D1D")
        if abs(leak[i]) >= 1.2:
            dy_l = 0.04 if i == 3 else 0.0
            ax2.text(leak[i] - 0.22, y[i] + 1.5 * h + dy_l, f"{leak[i]:+.2f}", va="center", ha="right", fontsize=8.3, color="#115E59")

    ax2.set_yticks(y)
    ax2.set_yticklabels([DS_LABELS[k] for k in DS_KEYS], fontsize=9.3)
    ax2.tick_params(axis="x", labelsize=9.3)
    ax2.invert_yaxis()
    ax2.set_xlim(-12.6, 5.6)
    ax2.set_xlabel(r"Additive Shift $= \mathrm{GTS}_{90}\ \mathrm{First} - \mathrm{LOO}$ (pp)", fontsize=10.0)
    ax2.set_title(r"(b) Four-Term Attribution (Shapley G/L)", fontsize=11.0, fontweight="bold", pad=8)
    ax2.grid(True, axis="x", alpha=0.55)
    ax2.legend(fontsize=7.8, loc="lower left", handlelength=1.25, labelspacing=0.32, frameon=True, framealpha=0.96)

    fig.tight_layout(w_pad=1.35)
    save_outputs(fig, "Fig1", out_dir, png_dir)


def draw_fig2(cf, v12, v13, out_dir, png_dir):
    """Fig 2: (a) First-Target Relative Equivalence (Primary) + (b) Multi-Target & Randomized-Tie Sensitivity."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 4.75), gridspec_kw={"width_ratios": [1.18, 1.02]})
    y_pos = np.arange(len(DS_KEYS))

    # Panel (a): Primary Relative TOST (+/-2%, +/-5%) & MDE_80%
    ax1.axvspan(-5.0, 5.0, color="#FEF3C7", alpha=0.52, zorder=0)
    ax1.axvspan(-2.0, 2.0, color="#D1FAE5", alpha=0.65, zorder=0)
    ax1.axvline(0.0, color="#1F2937", ls="--", lw=1.0, zorder=1)
    ax1.axvline(-2.0, color="#059669", ls=":", lw=1.0, zorder=1)
    ax1.axvline(2.0, color="#059669", ls=":", lw=1.0, zorder=1)
    ax1.axvline(-5.0, color="#D97706", ls=":", lw=0.9, zorder=1)
    ax1.axvline(5.0, color="#D97706", ls=":", lw=0.9, zorder=1)

    deg_cells = {("MovieLens-1M", "train_only"), ("Amazon_Beauty", "train_only")}
    dup_cells = {("Foursquare-TKY", "both"), ("Gowalla", "both")}

    for reg, dy, col, mk in [("train_only", -0.18, "#1D4ED8", "o"), ("both", 0.18, "#C53030", "s")]:
        for i, ds in enumerate(DS_KEYS):
            st = cf["splits"]["GTS_90"][ds]["stats"][reg]["ML_Exact_vs_Pure_Exp"]
            base = st["mean_b"]
            rel = st["rel_pct"]
            lo90_r = 100.0 * st["ci90"][0] / base if base > 1e-6 else 0.0
            hi90_r = 100.0 * st["ci90"][1] / base if base > 1e-6 else 0.0
            lo95_r = 100.0 * st["ci95"][0] / base if base > 1e-6 else 0.0
            hi95_r = 100.0 * st["ci95"][1] / base if base > 1e-6 else 0.0
            y = y_pos[i] + dy
            lo_cap, hi_cap = -12.0, 12.0
            lo95_c, hi95_c = max(lo95_r, lo_cap), min(hi95_r, hi_cap)
            lo90_c, hi90_c = max(lo90_r, lo_cap), min(hi90_r, hi_cap)
            ax1.plot([lo95_c, hi95_c], [y, y], color=col, lw=1.4, alpha=0.82, zorder=2)
            ax1.plot([lo90_c, hi90_c], [y, y], color=col, lw=3.2, alpha=0.95, zorder=3)
            if lo95_r < lo_cap:
                ax1.plot(lo_cap, y, marker="<", ms=5.0, color=col, zorder=4)
            if hi95_r > hi_cap:
                ax1.plot(hi_cap, y, marker=">", ms=5.0, color=col, zorder=4)
            m_fill = "white" if (ds, reg) in deg_cells else col
            ax1.plot(rel, y, marker=mk, ms=5.8, color=m_fill, markeredgecolor=col, markeredgewidth=1.2, zorder=4)

            x_txt = (hi_cap + 1.35) if hi95_r > hi_cap else (max(hi95_c, 5.4) + 0.65)
            mde_r = st["mde80_rel_pct"]
            if (ds, reg) in deg_cells:
                lbl = r"0.0% [Deg $\tau=\infty$]"
            elif (ds, reg) in dup_cells:
                lbl = f"{rel:+.2f}% [=Tr; 2%]"
            elif ds == "MovieLens-1M" and reg == "both":
                lbl = f"{rel:+.1f}% [Inc; {mde_r:.0f}%]"
            else:
                tag2 = "2%" if st["equiv_rel_2pct"] else ("5%" if st["equiv_rel_5pct"] else "Fail 5%")
                lbl = f"{rel:+.2f}% [{tag2}; {mde_r:.1f}%]"
            ax1.text(x_txt, y, lbl, va="center", fontsize=8.4, color=col)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([DS_LABELS[k] for k in DS_KEYS], fontsize=9.3)
    ax1.tick_params(axis="x", labelsize=9.3)
    ax1.set_ylim(7.85, -0.60)
    ax1.set_xlim(-13.4, 41.2)
    ax1.set_xlabel(r"Relative $\Delta\mathrm{NDCG@10}$: ML $-$ Exp (%, 90%/95% CI)", fontsize=10.0)
    ax1.set_title(r"(a) First-Target Relative TOST & $\mathrm{MDE}_{80\%}$", fontsize=10.8, fontweight="bold", pad=8)
    ax1.grid(True, axis="x", alpha=0.55)
    handles1 = [
        Patch(facecolor="#D1FAE5", edgecolor="#059669", label=r"$\pm 2\%$ Rel."),
        Patch(facecolor="#FEF3C7", edgecolor="#D97706", label=r"$\pm 5\%$ Rel."),
        Line2D([0], [0], color="#1D4ED8", marker="o", lw=2.2, label="Cal-Tr/Pos-Inf"),
        Line2D([0], [0], color="#C53030", marker="s", lw=2.2, label="Both"),
    ]
    ax1.legend(handles=handles1, fontsize=8.4, loc="lower center", ncol=2, frameon=True, framealpha=0.96)

    # Panel (b): Multi-Target Sensitivity + Randomized-Tie Successive overlay (A3b)
    ax2.axvspan(-0.50, 0.50, color="#D1FAE5", alpha=0.45, zorder=0)
    ax2.axvline(0.0, color="#1F2937", ls="--", lw=1.0, zorder=1)
    ax2.axvline(-0.50, color="#059669", ls=":", lw=0.9, zorder=1)
    ax2.axvline(0.50, color="#059669", ls=":", lw=0.9, zorder=1)

    t_specs = [
        ("First", -0.23, "#2563EB", "o", "First Target"),
        ("Last", 0.0, "#D97706", "s", "Last Target"),
        ("Successive", 0.23, "#C53030", "D", "Successive"),
    ]
    a3b = v13["a3b_successive_tie_sensitivity"]
    for tname, dy, col, mk, tlbl in t_specs:
        for i, ds in enumerate(DS_KEYS):
            st = v12["n1_multi_target"][ds][tname]["stats"]["both_ML_vs_Exp"]
            d = st["abs_diff"]
            lo95, hi95 = st["ci95"]
            y = y_pos[i] + dy
            ax2.plot([lo95, hi95], [y, y], color=col, lw=1.6, alpha=0.85, zorder=2)
            ax2.plot(d, y, marker=mk, ms=5.6, color=col, markeredgecolor="white", markeredgewidth=0.6, zorder=4)
            if tname == "Successive":
                ph = st.get("p_ttest_holm7", st["p_ttest"])
                star = "*" if ph < 0.05 else ""
                x_t = max(hi95, d) + 0.05
                ax2.text(x_t, y + 0.02, f"{d:+.2f}{star}", va="center", ha="left", fontsize=8.5, color=col, fontweight="bold" if star else "normal")
                if ds in a3b:
                    rd = a3b[ds]["summary"]["rand_bo_diff_mean"]
                    ax2.plot(rd, y, marker="^", ms=5.8, color="white", markeredgecolor="#111111", markeredgewidth=1.2, zorder=5)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([DS_SHORT[k] for k in DS_KEYS], fontsize=9.3)
    ax2.tick_params(axis="x", labelsize=9.3)
    ax2.set_ylim(7.85, -0.60)
    ax2.set_xlim(-1.05, 1.55)
    ax2.set_xlabel(r"Both $\Delta\mathrm{NDCG@10}$: ML $-$ Exp (pp, 95% CI)", fontsize=10.0)
    ax2.set_title(r"(b) Target Sensitivity (* Succ. $p_{\mathrm{H}}<0.05$)", fontsize=10.8, fontweight="bold", pad=8)
    ax2.grid(True, axis="x", alpha=0.55)
    handles2 = [
        Line2D([0], [0], color=col, marker=mk, lw=1.8, ms=5.6, label=tlbl) for _, _, col, mk, tlbl in t_specs
    ] + [
        Line2D([0], [0], color="#111111", marker="^", markerfacecolor="white", lw=0, ms=5.8, markeredgewidth=1.2, label="Succ. Rand-Tie"),
    ]
    ax2.legend(handles=handles2, fontsize=8.3, loc="lower center", ncol=2, frameon=True, framealpha=0.96)

    fig.tight_layout(w_pad=1.25)
    save_outputs(fig, "Fig2", out_dir, png_dir)


def draw_fig3(cf, ls, v12, out_dir, png_dir):
    """Fig 3: Larger print fonts across (a,b) Lmax Sensitivity + (c) Pos-Only vs Both ML (First & Succ)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.2, 4.05), gridspec_kw={"width_ratios": [1.0, 1.04, 1.18]})

    l_keys = ["20", "50", "200", "Full"]
    xs = np.arange(len(l_keys))

    def _n10(v):
        return float(v["NDCG@10"]) if isinstance(v, dict) else float(v)

    ml_lmax = ls["lmax"]["MovieLens-1M"]["by_Lmax"]
    ty_lmax = ls["lmax"]["Amazon_Toys"]["by_Lmax"]
    ax1.plot(xs, [_n10(ml_lmax[L]["train_only"]["Constant"]) for L in l_keys], marker="o", ls="--", lw=2.0, ms=5.4, color="#0D9488", label="ML1M Const")
    ax1.plot(xs, [_n10(ml_lmax[L]["both"]["Pure_Exp"]) for L in l_keys], marker="s", ls="-.", lw=1.9, ms=5.0, color="#2563EB", label="ML1M Exp")
    ax1.plot(xs, [_n10(ml_lmax[L]["both"]["ML_Exact"]) for L in l_keys], marker="D", ls="-", lw=2.1, ms=5.2, color="#C53030", label="ML1M ML")
    ax1.plot(xs, [_n10(ml_lmax[L]["positional_only"]) for L in l_keys], marker="^", ls=":", lw=2.0, ms=5.4, color="#6B46C1", label="ML1M Pos")
    ax1.plot(xs, [_n10(ty_lmax[L]["both"]["ML_Exact"]) for L in l_keys], marker="v", ls="-.", lw=1.9, ms=5.2, color="#D97706", label="Toys ML")
    ax1.axvspan(0.75, 1.25, color="#E2E8F0", alpha=0.55, zorder=0)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(l_keys, fontsize=9.6)
    ax1.tick_params(axis="y", labelsize=9.6)
    ax1.set_xlabel(r"Prefix Length $L_{\max}$", fontsize=10.4)
    ax1.set_ylabel("Test NDCG@10 (%)", fontsize=10.4)
    ax1.set_ylim(1.00, 3.08)
    ax1.set_title(r"(a) $L_{\max}$ (Masked)", fontsize=11.2, fontweight="bold", pad=7)
    ax1.grid(True, alpha=0.55)
    ax1.legend(fontsize=8.3, loc="lower left", ncol=2, columnspacing=0.65, handlelength=1.6, frameon=True, framealpha=0.95)

    fsq_lmax = ls["lmax"]["Foursquare-TKY"]["by_Lmax"]
    gow_lmax = ls["lmax"]["Gowalla"]["by_Lmax"]
    ax2.plot(xs, [_n10(fsq_lmax[L]["train_only"]["Constant"]) for L in l_keys], marker="o", ls="--", lw=1.9, ms=5.2, color="#0D9488", label="FSQ Const")
    ax2.plot(xs, [_n10(fsq_lmax[L]["both"]["Pure_Exp"]) for L in l_keys], marker="s", ls="-.", lw=1.9, ms=4.8, color="#2563EB", label="FSQ Exp")
    ax2.plot(xs, [_n10(fsq_lmax[L]["both"]["ML_Exact"]) for L in l_keys], marker="D", ls="-", lw=2.0, ms=5.0, color="#1E3A8A", label="FSQ ML")
    ax2.plot(xs, [_n10(fsq_lmax[L]["positional_only"]) for L in l_keys], marker="^", ls=":", lw=2.0, ms=5.4, color="#6B46C1", label="FSQ Pos")
    ax2.plot(xs, [_n10(gow_lmax[L]["train_only"]["Constant"]) for L in l_keys], marker="o", ls="--", lw=1.9, ms=5.2, color="#64748B", label="Gow Const")
    ax2.plot(xs, [_n10(gow_lmax[L]["both"]["ML_Exact"]) for L in l_keys], marker="D", ls="-", lw=2.0, ms=5.0, color="#C53030", label="Gow ML")
    ax2.plot(xs, [_n10(gow_lmax[L]["positional_only"]) for L in l_keys], marker="^", ls=":", lw=2.0, ms=5.4, color="#9333EA", label="Gow Pos")
    ax2.axvspan(0.75, 1.25, color="#E2E8F0", alpha=0.55, zorder=0)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(l_keys, fontsize=9.6)
    ax2.tick_params(axis="y", labelsize=9.6)
    ax2.set_xlabel(r"Prefix Length $L_{\max}$", fontsize=10.4)
    ax2.set_ylabel("Unmasked NDCG@10 (%)", fontsize=10.4)
    ax2.set_ylim(30.0, 45.8)
    ax2.set_title(r"(b) $L_{\max}$ (Mobility)", fontsize=11.2, fontweight="bold", pad=7)
    ax2.grid(True, alpha=0.55)
    ax2.legend(fontsize=8.1, loc="center right", bbox_to_anchor=(0.99, 0.57), ncol=2, columnspacing=0.6, handlelength=1.45, frameon=True, framealpha=0.95)

    # Panel (c): Larger fonts (B9)
    y3 = np.arange(len(DS_KEYS))
    h3 = 0.35
    d_first = [cf["splits"]["GTS_90"][k]["stats"]["horizon_and_repeat"]["PositionalOnly_vs_Both_ML_Exact"]["abs_diff"] for k in DS_KEYS]
    p_first = [cf["splits"]["GTS_90"][k]["stats"]["horizon_and_repeat"]["PositionalOnly_vs_Both_ML_Exact"]["p_ttest_holm7"] for k in DS_KEYS]
    d_succ = [v12["n1_multi_target"][k]["Successive"]["stats"]["pos_only_vs_Both_ML"]["abs_diff"] for k in DS_KEYS]
    p_succ = [v12["n1_multi_target"][k]["Successive"]["stats"]["pos_only_vs_Both_ML"]["p_ttest_holm7"] for k in DS_KEYS]

    ax3.axvline(0.0, color="#111111", lw=1.0)
    ax3.barh(y3 - h3 / 2, d_first, height=h3, color="#6B46C1", edgecolor="#1F2937", lw=0.6, alpha=0.90, label=r"First (* $p_{\mathrm{H}}<.05$)")
    ax3.barh(y3 + h3 / 2, d_succ, height=h3, color="#0D9488", edgecolor="#1F2937", lw=0.6, alpha=0.88, label=r"Succ. (* $p_{\mathrm{H}}<.05$)")

    for i in range(len(DS_KEYS)):
        st1 = "*" if p_first[i] < 0.05 else ""
        st2 = "*" if p_succ[i] < 0.05 else ""
        x1 = d_first[i] + (0.028 if d_first[i] >= 0 else -0.028)
        ax3.text(x1, y3[i] - h3 / 2, f"{d_first[i]:+.2f}{st1}", va="center", ha=("left" if d_first[i] >= 0 else "right"), fontsize=9.0, color="#4C1D95", fontweight="bold" if st1 else "normal")
        x2 = d_succ[i] + (0.028 if d_succ[i] >= 0 else -0.028)
        ax3.text(x2, y3[i] + h3 / 2, f"{d_succ[i]:+.2f}{st2}", va="center", ha=("left" if d_succ[i] >= 0 else "right"), fontsize=9.0, color="#115E59", fontweight="bold" if st2 else "normal")

    ax3.set_yticks(y3)
    ax3.set_yticklabels([DS_SHORT[k] for k in DS_KEYS], fontsize=9.6)
    ax3.tick_params(axis="x", labelsize=9.6)
    ax3.set_ylim(6.70, -2.25)
    ax3.set_xlim(-0.56, 0.86)
    ax3.set_xlabel(r"Pos-Only $-$ Both ML (pp)", fontsize=10.4)
    ax3.set_title(r"(c) Pos-Only vs. Both ML", fontsize=11.2, fontweight="bold", pad=7)
    ax3.grid(True, axis="x", alpha=0.55)
    ax3.legend(fontsize=8.8, loc="upper center", frameon=True, framealpha=0.96)

    fig.tight_layout(w_pad=1.05)
    save_outputs(fig, "Fig3", out_dir, png_dir)


def draw_fig4(cf, out_dir, png_dir):
    """Fig 4: (a) Pitfall 1 Cross-Mode Mismatch + (b) Pitfall 2 Narrow Grid + (c) Mobility Repeat Baselines."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.3, 4.10), gridspec_kw={"width_ratios": [1.04, 1.12, 1.08]})

    groups = [
        "FSQ\n" + r"($\mathrm{GTS}_{90}$)",
        "FSQ\n(LOO)",
        "Gow.\n" + r"($\mathrm{GTS}_{90}$)",
        "Gow.\n(LOO)",
    ]
    recs_p1 = [
        cf["splits"]["GTS_90"]["Foursquare-TKY"],
        cf["splits"]["LOO"]["Foursquare-TKY"],
        cf["splits"]["GTS_90"]["Gowalla"],
        cf["splits"]["LOO"]["Gowalla"],
    ]
    mask_exp = [r["pitfall2_narrow_baseline"]["pitfall1_masked_tauinf_Pure_Exp"]["unmasked_test"]["NDCG@10"] for r in recs_p1]
    mask_ml = [r["pitfall2_narrow_baseline"]["pitfall1_masked_tauinf_ML_Exact"]["unmasked_test"]["NDCG@10"] for r in recs_p1]
    unm_exp = [r["train_only"]["Pure_Exp"]["NDCG@10"] for r in recs_p1]
    unm_ml = [r["train_only"]["ML_Exact"]["NDCG@10"] for r in recs_p1]

    xp = np.arange(len(groups))
    w = 0.20
    ax1.bar(xp - 1.5 * w, mask_exp, width=w, color="#CBD5E1", edgecolor="#475569", label=r"Exp (Mask $\tau_{\mathrm{inf}}$)")
    ax1.bar(xp - 0.5 * w, mask_ml, width=w, color="#F87171", edgecolor="#991B1B", label=r"ML (Mask $\tau_{\mathrm{inf}}$)")
    ax1.bar(xp + 0.5 * w, unm_exp, width=w, color="#64748B", edgecolor="#1E293B", label=r"Exp (Mode $\tau_{\mathrm{inf}}$)")
    ax1.bar(xp + 1.5 * w, unm_ml, width=w, color="#B91C1C", edgecolor="#7F1D1D", label=r"ML (Mode $\tau_{\mathrm{inf}}$)")

    ann_cfg = [
        (0, "+7.33", (xp[0] - 0.22 * w, mask_ml[0] + 7.2), "right"),
        (1, "+7.55", (xp[1] - 1.60 * w, 40.0), "center"),
        (2, "+0.99", (xp[2] + 0.55 * w, 49.5), "center"),
        (3, "-0.16", (xp[3] - 0.90 * w, 44.5), "center"),
    ]
    for idx, tag, xyt, ha_v in ann_cfg:
        ax1.annotate(
            tag,
            xy=(xp[idx] - 0.5 * w, mask_ml[idx]),
            xytext=xyt,
            fontsize=8.3,
            fontweight="bold",
            color="#7F1D1D",
            ha=ha_v,
            arrowprops={"arrowstyle": "->", "color": "#991B1B", "lw": 0.9},
        )
    ax1.set_xticks(xp)
    ax1.set_xticklabels(groups, fontsize=9.1)
    ax1.tick_params(axis="y", labelsize=9.5)
    ax1.set_xlim(-0.82, 3.55)
    ax1.set_ylim(0, 62.5)
    ax1.set_ylabel("Unmasked NDCG@10 (%)", fontsize=10.2)
    ax1.set_title(r"(a) Pitfall 1: Cross-Mode $\tau_{\mathrm{inf}}$", fontsize=11.0, fontweight="bold", pad=7)
    ax1.grid(True, axis="y", alpha=0.55)
    ax1.legend(fontsize=7.8, loc="upper left", handlelength=1.1, labelspacing=0.30, frameon=True, framealpha=0.95)

    # Panel (b): Pitfall 2 Narrow Grid vs Aligned Inf-Grid (Tr and Bo)
    y2 = np.arange(len(DS_KEYS))
    narrow_tr = [cf["splits"]["GTS_90"][k]["stats"]["pitfall2"]["ML_minus_NarrowExp_TrainOnly"]["abs_diff"] for k in DS_KEYS]
    wide_tr = [cf["splits"]["GTS_90"][k]["stats"]["pitfall2"]["ML_minus_WideExp_TrainOnly"]["abs_diff"] for k in DS_KEYS]
    narrow_bo = [cf["splits"]["GTS_90"][k]["stats"]["pitfall2"]["ML_minus_NarrowExp_Both"]["abs_diff"] for k in DS_KEYS]
    wide_bo = [cf["splits"]["GTS_90"][k]["stats"]["pitfall2"]["ML_minus_WideExp_Both"]["abs_diff"] for k in DS_KEYS]
    h = 0.20

    ax2.axvline(0.0, color="#111111", lw=0.95)
    ax2.axvspan(-0.5, 0.5, color="#D1FAE5", alpha=0.55, zorder=0, label=r"$\pm 0.50$ pp")
    ax2.barh(y2 - 1.5 * h, narrow_tr, height=h, color="#FCA5A5", edgecolor="#991B1B", lw=0.6, label="Narrow (Tr)")
    ax2.barh(y2 - 0.5 * h, narrow_bo, height=h, color="#EF4444", edgecolor="#7F1D1D", lw=0.6, label="Narrow (Bo)")
    ax2.barh(y2 + 0.5 * h, wide_tr, height=h, color="#93C5FD", edgecolor="#1E40AF", lw=0.6, label=r"Aligned $\infty$ (Tr)")
    ax2.barh(y2 + 1.5 * h, wide_bo, height=h, color="#1D4ED8", edgecolor="#1E3A8A", lw=0.6, label=r"Aligned $\infty$ (Bo)")
    for i in range(len(DS_KEYS)):
        if narrow_bo[i] > 1.0:
            ax2.text(narrow_bo[i] + 0.25, y2[i] - 0.40 * h, f"+{narrow_bo[i]:.2f}", va="center", fontsize=8.8, color="#7F1D1D", fontweight="bold")
        if narrow_tr[i] > 1.0:
            ax2.text(narrow_tr[i] + 0.25, y2[i] - 1.60 * h, f"+{narrow_tr[i]:.2f}", va="center", fontsize=8.8, color="#991B1B")

    ax2.set_yticks(y2)
    ax2.set_yticklabels([DS_SHORT[k] for k in DS_KEYS], fontsize=9.4)
    ax2.tick_params(axis="x", labelsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.85, 14.5)
    ax2.set_xlabel(r"$\Delta$NDCG@10: ML $-$ Exp (pp)", fontsize=10.2)
    ax2.set_title(r"(b) Pitfall 2: Narrow vs. Aligned", fontsize=11.0, fontweight="bold", pad=7)
    ax2.grid(True, axis="x", alpha=0.55)
    ax2.legend(fontsize=8.2, loc="center right", handlelength=1.4, frameon=True, framealpha=0.95)

    # Panel (c): Mobility Baselines at Lmax=50
    models_c = ["SLIST", "Const.", "Exp Bo", "ML Bo", "Pos-Only", "ACT-R", "Pers.F", "ML+ACTR"]
    fsq = cf["splits"]["GTS_90"]["Foursquare-TKY"]
    gow = cf["splits"]["GTS_90"]["Gowalla"]

    def get_mob_vals(r):
        rs = r["repeat_and_slist"]
        return [
            rs["SLIST"]["NDCG@10"],
            r["both"]["Constant"]["NDCG@10"],
            r["both"]["Pure_Exp"]["NDCG@10"],
            r["both"]["ML_Exact"]["NDCG@10"],
            r["positional_only"]["NDCG@10"],
            rs["ACT_R"]["NDCG@10"],
            rs["Personal_Freq"]["NDCG@10"],
            rs["TALE_ML_plus_ACTR"]["NDCG@10"],
        ]

    v_fsq = get_mob_vals(fsq)
    v_gow = get_mob_vals(gow)
    y3 = np.arange(len(models_c))
    h3 = 0.37
    ax3.barh(y3 - h3 / 2, v_fsq, height=h3, color="#2563EB", edgecolor="#1E3A8A", lw=0.6, label="FSQ-TKY")
    ax3.barh(y3 + h3 / 2, v_gow, height=h3, color="#C53030", edgecolor="#7F1D1D", lw=0.6, label="Gowalla")
    for i in range(len(models_c)):
        ax3.text(v_fsq[i] + 0.40, y3[i] - h3 / 2, f"{v_fsq[i]:.2f}", va="center", fontsize=8.6, color="#1E3A8A")
        ax3.text(v_gow[i] + 0.40, y3[i] + h3 / 2, f"{v_gow[i]:.2f}", va="center", fontsize=8.6, color="#7F1D1D")

    ax3.set_yticks(y3)
    ax3.set_yticklabels(models_c, fontsize=9.2)
    ax3.tick_params(axis="x", labelsize=9.5)
    ax3.set_ylim(7.65, -1.75)
    ax3.set_xlim(25.0, 53.6)
    ax3.set_xlabel(r"Unmasked $\mathrm{GTS}_{90}$ NDCG@10 (%)", fontsize=10.2)
    ax3.set_title(r"(c) Repeat Baselines ($L_{50}$)", fontsize=11.0, fontweight="bold", pad=7)
    ax3.grid(True, axis="x", alpha=0.55)
    ax3.legend(fontsize=8.4, loc="upper center", ncol=2, handlelength=1.35, columnspacing=0.8, frameon=True, framealpha=0.96)

    fig.tight_layout(w_pad=1.05)
    save_outputs(fig, "Fig4", out_dir, png_dir)


def draw_fig5(ls, v12, out_dir, png_dir):
    """Fig 5: Larger fonts (B9) + periodic symbol \rho (B6)."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.2, 4.15), gridspec_kw={"width_ratios": [1.05, 1.05, 1.08]})

    # Panel (a): FSQ-TKY macro venue categories
    fcat = ls["secondary"]["fsq_venue_categories"]
    cats = [
        ("Work, Campus & Home", "Work/Camp."),
        ("Dining, Cafes & Bars", "Dining/Bar"),
        ("Local Retail & Shopping", "Retail/Shop"),
        ("Transit & Commute", "Transit"),
        ("Fitness, Leisure & Culture", "Fitness/Cul."),
        ("Hotels & Other", "Hotels/Oth."),
    ]
    cat_keys = [c[0] for c in cats if c[0] in fcat]
    cat_labs = [f"{c[1]}\n(n={fcat[c[0]]['n']})" for c in cats if c[0] in fcat]
    short_d = [fcat[k]["short_diff"]["abs_diff"] for k in cat_keys]
    tr_d = [fcat[k]["tr_diff"]["abs_diff"] for k in cat_keys]
    y1 = np.arange(len(cat_keys))
    h1 = 0.36
    ax1.axvline(0.0, color="#111111", lw=0.95)
    ax1.barh(y1 - h1 / 2, short_d, height=h1, color="#D97706", edgecolor="#78350F", lw=0.6, label=r"Short-$\tau$")
    ax1.barh(y1 + h1 / 2, tr_d, height=h1, color="#2563EB", edgecolor="#1E3A8A", lw=0.6, label="Calib. Tr")
    for i, k in enumerate(cat_keys):
        p_s = fcat[k]["short_diff"]["p_holm6"]
        st = "*" if p_s < 0.05 else ""
        ax1.text(max(short_d[i], 0) + 0.25, y1[i] - h1 / 2, f"{short_d[i]:+.2f}{st}", va="center", fontsize=8.9, color="#78350F", fontweight="bold" if st else "normal")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(cat_labs, fontsize=9.1)
    ax1.tick_params(axis="x", labelsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlim(-4.8, 10.6)
    ax1.set_xlabel(r"$\Delta$NDCG@10 (pp, * $p_{\mathrm{H}}<.05$)", fontsize=10.2)
    ax1.set_title(r"(a) FSQ Category Lift", fontsize=11.0, fontweight="bold", pad=7)
    ax1.grid(True, axis="x", alpha=0.55)
    ax1.legend(fontsize=8.5, loc="lower right", handlelength=1.4, frameon=True, framealpha=0.95)

    # Panel (b): Periodic Modulation using \rho (B6!)
    per = ls["secondary"]["periodic_and_shuffled_ts"]
    x2 = np.arange(len(DS_KEYS))
    w2 = 0.19
    ax2.axhline(0.0, color="#111111", lw=0.95)
    v_full = [per[ds]["means"]["Full_Osc"] - per[ds]["means"]["No_Osc"] for ds in DS_KEYS]
    v_env = [per[ds]["means"]["Envelope_Only"] - per[ds]["means"]["No_Osc"] for ds in DS_KEYS]
    v_rnd = [per[ds]["means"]["Random_Per"] - per[ds]["means"]["No_Osc"] for ds in DS_KEYS]
    v_tun = [v12["n9_n10_diagnostics"][ds]["periodic_tuned_vs_fixed"]["tuned_minus_no_pp"] for ds in DS_KEYS]

    ax2.bar(x2 - 1.5 * w2, v_full, width=w2, color="#DC2626", edgecolor="#1F2937", lw=0.5, label=r"Fix $\rho=.25$")
    ax2.bar(x2 - 0.5 * w2, v_env, width=w2, color="#D97706", edgecolor="#1F2937", lw=0.5, label="Envelope")
    ax2.bar(x2 + 0.5 * w2, v_rnd, width=w2, color="#64748B", edgecolor="#1F2937", lw=0.5, label="Random")
    ax2.bar(x2 + 1.5 * w2, v_tun, width=w2, color="#059669", edgecolor="#064E3B", lw=0.6, label=r"Tuned $\rho^{*}$")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["ML1M", "Kuai", "Toys", "Bty", "Sprt", "FSQ", "Gow"], fontsize=8.9, rotation=38, ha="right")
    ax2.tick_params(axis="y", labelsize=9.5)
    ax2.set_ylim(-0.34, 0.45)
    ax2.set_ylabel(r"$\Delta$NDCG@10 vs. No-Osc (pp)", fontsize=10.2)
    ax2.set_title(r"(b) Periodic: Fixed vs. $\rho^{*}$", fontsize=11.0, fontweight="bold", pad=7)
    ax2.grid(True, axis="y", alpha=0.55)
    ax2.legend(fontsize=8.3, loc="upper left", ncol=2, columnspacing=0.6, handlelength=1.35, frameon=True, framealpha=0.95)

    # Panel (c): Beyond-Accuracy Trade-Off on Mobility GTS90 (ARP@10 vs NDCG@10)
    ba = ls["secondary"]["beyond_accuracy"]
    mob_models = [
        ("Pure_Exp", "Exp", "o", "#4A5568"),
        ("TALE_Clipped", "Clipped", "s", "#1B9E77"),
        ("Log_Decay", "Log", "^", "#2B6CB0"),
        ("ML_Exact", "ML", "D", "#C53030"),
        ("ACT-R", "ACT-R", "P", "#D97706"),
        ("TALE_ML_plus_ACTR", "ML+ACT-R", "*", "#7C3AED"),
    ]
    fsq_offsets = {
        "Pure_Exp": (-8, -14, "center"),
        "ML_Exact": (0, -14, "center"),
        "ACT-R": (-10, -13, "right"),
        "TALE_ML_plus_ACTR": (6, 14, "center"),
    }
    gow_offsets = {
        "Pure_Exp": (-4, -15, "center"),
        "ML_Exact": (12, -14, "left"),
        "ACT-R": (9, 6, "left"),
        "TALE_ML_plus_ACTR": (10, 6, "left"),
    }
    for ds, ds_lbl, ls_ds, off_map in [("Foursquare-TKY", "FSQ-TKY", "-", fsq_offsets), ("Gowalla", "Gowalla", "--", gow_offsets)]:
        md = ba[ds]["models"]
        xs_c = [md[mk]["ARP@10"] for mk, _, _, _ in mob_models if mk in md]
        ys_c = [md[mk]["NDCG@10_check"] for mk, _, _, _ in mob_models if mk in md]
        order = np.argsort(xs_c)
        ax3.plot(np.array(xs_c)[order], np.array(ys_c)[order], ls=ls_ds, color="#94A3B8", lw=1.2, zorder=1)
        for mk, mlab, mkr, col in mob_models:
            if mk not in md:
                continue
            xv, yv = md[mk]["ARP@10"], md[mk]["NDCG@10_check"]
            msz = 125 if mk == "TALE_ML_plus_ACTR" else 62
            ax3.scatter(xv, yv, s=msz, marker=mkr, color=col, edgecolor="white", lw=0.7, zorder=4)
            if mk in off_map:
                dx_pt, dy_pt, ha_v = off_map[mk]
                ax3.annotate(
                    mlab,
                    xy=(xv, yv),
                    xytext=(dx_pt, dy_pt),
                    textcoords="offset points",
                    fontsize=8.8,
                    fontweight="bold" if mk == "TALE_ML_plus_ACTR" else "normal",
                    color=col,
                    ha=ha_v,
                    va="center",
                    zorder=5,
                )

    ax3.tick_params(axis="both", labelsize=9.5)
    ax3.set_xlabel("ARP@10 (lower = less bias)", fontsize=10.2)
    ax3.set_ylabel(r"Unmasked $\mathrm{GTS}_{90}$ NDCG@10 (%)", fontsize=10.2)
    ax3.set_xlim(0, 1650)
    ax3.set_ylim(33.4, 46.2)
    ax3.set_title(r"(c) Accuracy vs. Popularity", fontsize=11.0, fontweight="bold", pad=7)
    ax3.grid(True, alpha=0.55)
    leg_c = [
        Line2D([0], [0], color="#94A3B8", ls="-", lw=1.4, label="FSQ-TKY"),
        Line2D([0], [0], color="#94A3B8", ls="--", lw=1.4, label="Gowalla"),
    ] + [
        Line2D([0], [0], color="w", marker=mkr, markerfacecolor=col, ms=7.2, label=mlab)
        for _, mlab, mkr, col in mob_models
    ]
    ax3.legend(handles=leg_c, fontsize=8.0, loc="lower left", handlelength=1.2, labelspacing=0.28, frameon=True, framealpha=0.96)

    fig.tight_layout(w_pad=1.05)
    save_outputs(fig, "Fig5", out_dir, png_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res_dir", default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--png_dir", default=None)
    args = ap.parse_args()

    res_dir, out_dir, png_dir = resolve_dirs(args.res_dir, args.out_dir, args.png_dir)
    cf = json.load(open(res_dir / "v11_closed_form_results.json", "r", encoding="utf-8"))
    ls = json.load(open(res_dir / "v11_lmax_and_secondary_results.json", "r", encoding="utf-8"))
    v12 = json.load(open(res_dir / "v12_audit_and_sensitivity_results.json", "r", encoding="utf-8"))
    v13 = json.load(open(res_dir / "v13_audit_results.json", "r", encoding="utf-8"))

    draw_fig1(v12, out_dir, png_dir)
    draw_fig2(cf, v12, v13, out_dir, png_dir)
    draw_fig3(cf, ls, v12, out_dir, png_dir)
    draw_fig4(cf, out_dir, png_dir)
    draw_fig5(ls, v12, out_dir, png_dir)
    print(f"All 5 V14 figures generated cleanly -> {out_dir}" + (f" & 300-DPI PNGs -> {png_dir}" if png_dir else ""))


if __name__ == "__main__":
    main()
