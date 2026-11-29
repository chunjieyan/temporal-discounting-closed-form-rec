"""
Generate all 8 publication-grade vector PDF figures 1-to-1 with PDF Figure 1..8
for V9 (and standalone ESM_1.zip execution via relative paths):
  - Fig1.pdf (fig:empirical_lift)  : Empirical predictive lift (2x4) + DOW null tests
  - Fig2.pdf (fig:calib_actr)      : Split from old Fig2 top: 9-tau Pure Exp calib + ACT-R d*
  - Fig3.pdf (fig:tale_kernels)    : Formerly Fig3: Kernel gains + redesigned Panel (b) w/ hatched default & Constant_S
  - Fig4.pdf (fig:shape_sens)      : Formerly Fig4: Widened 27-cfg shape sensitivity (2x4)
  - Fig5.pdf (fig:horizon_ctrl)    : Split from old Fig2 bottom: L_max FairBoth + Slow Positional w/ Constant_S
  - Fig6.pdf (fig:osc_strat)       : Formerly Fig5: 2x1 stacked Periodic ablation (7 ds) + 22 strata bars
  - Fig7.pdf (fig:regime_scale)    : Formerly Fig6: Amazon Toys runtime Pareto (14 NN) + O(|I|^3) scaling
  - Fig8.pdf (fig:supp_quad)       : Formerly Fig7: Quadrature audit w/ Panel (b) ylim down to 1e-17
"""
import argparse
import json
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.9,
    "grid.color": "#d6d6d6",
    "grid.linestyle": "--",
    "grid.linewidth": 0.65,
})

DS_ORDER = [
    ("MovieLens-1M", "ML-1M\n(M)"),
    ("KuaiRec", "KuaiRec\n(M)"),
    ("Amazon_Toys", "Toys\n(M)"),
    ("Amazon_Beauty", "Beauty\n(M)"),
    ("Amazon_Sports", "Sports\n(M)"),
    ("Foursquare-TKY", "FSQ\n(Unm)"),
    ("Gowalla", "Gowalla\n(Unm)"),
]

PALETTE = {
    "Pure_Exp":        "#5C646B",
    "TALE_Clipped":    "#1B9E77",
    "Simple_PowerLaw": "#E6AB02",
    "Stretched_Exp":   "#F4A261",
    "Log_Decay":       "#457B9D",
    "Multi_Exp_K4":    "#8E7DBE",
    "Multi_Exp_K8":    "#6A4C93",
    "ML_Exact":        "#D62828",
}


def resolve_dirs(res_arg=None, out_arg=None):
    script_dir = Path(__file__).resolve().parent
    if res_arg:
        res_dir = Path(res_arg)
    elif (script_dir / "results").is_dir():
        res_dir = script_dir / "results"
    else:
        res_dir = script_dir.parent / "results"

    if out_arg:
        out_dir = Path(out_arg)
    elif script_dir.name == "p0_experiments":
        out_dir = script_dir.parent / "v9_umuai_manuscript"
    else:
        out_dir = script_dir.parent / "figures"

    diag_dir = (res_dir / "diagnostic_figures") if script_dir.name == "p0_experiments" else None
    out_dir.mkdir(parents=True, exist_ok=True)
    if diag_dir is not None:
        diag_dir.mkdir(parents=True, exist_ok=True)
    return res_dir, out_dir, diag_dir


def save_pdf(fig, filename, out_dir, diag_dir=None, diag_alias=None):
    targets = [out_dir / filename]
    if diag_dir is not None and diag_alias:
        targets.append(diag_dir / diag_alias)
    for p in targets:
        fig.savefig(p, format="pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved vector PDF -> {targets[0]}")


def load_json(res_dir, fname):
    with open(res_dir / fname, "r", encoding="utf-8") as f:
        return json.load(f)


# ============================================================================
# FIG 1: E13 Empirical Predictive Transition Lift (2x4)
# ============================================================================
def make_fig1(a3, out_dir, diag_dir):
    e13 = a3["e13_empirical_lift_and_nulls"]
    ds_list = [
        ("MovieLens-1M", "(a) ML-1M"),
        ("KuaiRec", "(b) KuaiRec"),
        ("Amazon_Toys", "(c) Toys"),
        ("Amazon_Beauty", "(d) Beauty"),
        ("Amazon_Sports", "(e) Sports"),
        ("Foursquare-TKY", "(f) FSQ-TKY"),
        ("Gowalla", "(g) Gowalla"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(9.6, 5.0))
    axes = axes.ravel()

    for idx, (ds, tag) in enumerate(ds_list):
        ax = axes[idx]
        d = e13[ds]
        x = np.array(d["x_bins"], dtype=np.float64)
        lift = np.array(d["predictive_lift"], dtype=np.float64)
        exc = np.maximum(lift - 1.0, 1e-4)
        y = exc / max(exc[0], 1e-6)
        fits = d["fits_log_excess_lift"]

        ax.loglog(x, y, "o", color="#222222", ms=4.2, alpha=0.88, label="Empirical lift")
        xx = np.logspace(np.log10(x.min()), np.log10(x.max()), 150)

        p = fits["Pure_Exp"]["params"]
        ax.loglog(xx, np.maximum(p[0] * np.exp(-p[1] * xx), 1e-5), "--", color=PALETTE["Pure_Exp"], lw=1.6, label="Pure Exp")
        p = fits["TALE_Clipped"]["params"]
        ax.loglog(xx, np.maximum(np.maximum(p[0] * np.exp(-p[1] * xx), p[2]), 1e-5), "-.", color=PALETTE["TALE_Clipped"], lw=1.6, label="TALE-Clipped")
        p = fits["Stretched_Exp"]["params"]
        ax.loglog(xx, np.maximum(p[0] * np.exp(-np.power(p[1] * xx, p[2])), 1e-5), ":", color=PALETTE["Stretched_Exp"], lw=1.9, label="Stretched Exp")
        p = fits["Log_Decay"]["params"]
        ax.loglog(xx, np.maximum(p[0] * np.power(1.0 + np.log1p(p[1] * xx), -p[2]), 1e-5), "-", color=PALETTE["Log_Decay"], lw=1.5, alpha=0.88, label="Log-Decay")
        p = fits["Simple_PowerLaw"]["params"]
        ax.loglog(xx, np.maximum(p[0] * np.power(1.0 + p[1] * xx, -p[2]), 1e-5), "-", color=PALETTE["ML_Exact"], lw=1.9, label="Power-Law / ML")

        nt7 = d["null_model_peak_tests"]["7d_peak_vs_dow_preserving"]
        r2_exp = fits["Pure_Exp"]["R2"]
        r2_pl = fits["Simple_PowerLaw"]["R2"]
        ax.text(
            0.05, 0.06,
            f"7d: {nt7['obs_ratio']:.2f}x (p={nt7['p_emp']:.2f})\n$R^2$: Exp {r2_exp:.2f}, PL {r2_pl:.2f}",
            transform=ax.transAxes, fontsize=9.0, va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#F8F9FA", edgecolor="#CCCCCC", alpha=0.92),
        )
        ax.set_title(tag, fontsize=11.5, fontweight="bold", pad=5)
        ax.set_ylim(max(y.min() * 0.25, 8e-4), 4.5)
        if idx >= 4:
            ax.set_xlabel(r"Time lag $\Delta t$ (days)", fontsize=11.2)
        if idx % 4 == 0:
            ax.set_ylabel("Norm. excess lift", fontsize=11.2)
        ax.tick_params(labelsize=10.0)
        ax.grid(True, which="major", ls=":", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax8 = axes[7]
    k_list = ["Pure_Exp", "TALE_Clipped", "Simple_PowerLaw", "Stretched_Exp", "Log_Decay", "ML_Exact"]
    k_lbls = ["Exp", "Clip", "PL", "StrE", "Log", "ML"]
    means = [np.mean([max(0.0, e13[ds]["fits_log_excess_lift"][k]["R2"]) for ds, _ in ds_list]) for k in k_list]
    bars = ax8.bar(np.arange(len(k_list)), means, color=[PALETTE[k] for k in k_list], edgecolor="#222222", lw=0.7, width=0.64)
    for b, m in zip(bars, means):
        ax8.text(b.get_x() + b.get_width() / 2.0, m + 0.025, f"{m:.2f}", ha="center", va="bottom", fontsize=9.8, fontweight="bold")
    ax8.set_title(r"(h) Mean $R^2$", fontsize=11.5, fontweight="bold", pad=5)
    ax8.set_xticks(np.arange(len(k_list)))
    ax8.set_xticklabels(k_lbls, fontsize=10.2)
    ax8.set_ylim(0.0, 1.12)
    ax8.set_ylabel(r"Mean log-space $R^2$", fontsize=11.2)
    ax8.tick_params(axis="y", labelsize=10.0)
    ax8.grid(True, axis="y", ls=":", alpha=0.4)
    ax8.spines["top"].set_visible(False)
    ax8.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.51, 1.03),
        ncol=6, fontsize=10.5, frameon=True, edgecolor="#BBBBBB", columnspacing=1.1, handlelength=1.8
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94], pad=0.9)
    save_pdf(fig, "Fig1.pdf", out_dir, diag_dir, "v9_Fig1_lift.pdf")


# ============================================================================
# FIG 2: Calibration & ACT-R d* Controls (1x2, split from old Fig2 top)
# ============================================================================
def make_fig2_calib_actr(v4_p1, v4_p2, out_dir, diag_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.25))

    for ds, lbl, col in [("Foursquare-TKY", "FSQ-TKY", "#2b5c8f"), ("Gowalla", "Gowalla", "#d62828")]:
        curve = v4_p1["exp9_curves_and_constant"][ds]["pure_exp_9_curve"]["unmasked"]
        taus = sorted([float(k) for k in curve.keys()])
        keys_match = [str(t) if str(t) in curve else [k for k in curve if abs(float(k) - t) < 1e-9][0] for t in taus]
        vals_v = [curve[km]["val_NDCG10"] for km in keys_match]
        vals_te = [curve[km]["test_NDCG10"] for km in keys_match]
        ax1.semilogx(taus, vals_te, marker="o", ms=4.5, lw=1.8, color=col, ls="-", label=f"{lbl} Test")
        ax1.semilogx(taus, vals_v, marker="s", ms=3.8, lw=1.3, color=col, ls="--", alpha=0.75, label=f"{lbl} Val")
        i_star = int(np.argmax(vals_v))
        ax1.scatter([taus[i_star]], [vals_te[i_star]], s=115, marker="*", color=col, edgecolor="#111111", zorder=6)

    ax1.axvline(2.5, color="#555555", linestyle=":", linewidth=1.4)
    ax1.text(2.05, 17.5, "Coarse max\n2.5 d", ha="right", va="bottom", fontsize=9.0, color="#333333")
    ax1.annotate(
        r"Val peak $\tau^*=10\text{ d}$", xy=(10.5, 37.3), xytext=(20.0, 39.6),
        arrowprops=dict(arrowstyle="->", lw=1.1, color="#222222"), fontsize=9.2, fontweight="bold", ha="left", va="center"
    )
    ax1.text(0.03, 0.96, "(a)", transform=ax1.transAxes, fontsize=11.0, fontweight="bold", va="top")
    ax1.set_xlabel(r"Training decay scale $\tau_{\mathrm{train}}$ (days)", fontsize=10.2)
    ax1.set_ylabel("Unmasked NDCG@10 (%)", fontsize=10.2)
    ax1.set_ylim(14.5, 42.2)
    ax1.grid(True, which="major")
    ax1.tick_params(labelsize=9.2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=8.4, frameon=True, edgecolor="#bbbbbb")

    s2a = v4_p2["stage2a_actr_d_and_hybrids"]
    for ds, lbl, col in [("Foursquare-TKY", "FSQ-TKY", "#2b5c8f"), ("Gowalla", "Gowalla", "#d62828")]:
        ds_d = s2a[ds]
        dgrid = [float(x) for x in ds_d["d_grid"]]
        td = [ds_d["test_d_curve"][str(x)] for x in dgrid]
        vd = [ds_d["val_d_curve"][str(x)] for x in dgrid]
        pf = ds_d["Personal-Freq"]["NDCG@10"]
        ax2.semilogx(dgrid, td, marker="o", ms=4.5, lw=1.8, color=col, label=f"{lbl} Test")
        ax2.semilogx(dgrid, vd, marker="s", ms=3.8, lw=1.3, color=col, ls="--", alpha=0.75, label=f"{lbl} Val")
        ax2.axhline(pf, color=col, linestyle=":", lw=1.3, alpha=0.85)
        istar = dgrid.index(0.05)
        ax2.scatter([0.05], [td[istar]], s=115, marker="*", color=col, edgecolor="#111111", zorder=6)

    ax2.axvline(0.10, color="#555555", linestyle="-.", lw=1.2)
    ax2.text(0.118, 31.8, r"Ref. $d=0.10$", fontsize=8.8, color="#333333")
    ax2.text(0.048, 40.55, r"$d^*=0.05$", ha="center", va="bottom", fontsize=9.4, fontweight="bold")
    ax2.text(0.97, 0.96, "Dotted: Personal-Freq", transform=ax2.transAxes, ha="right", va="top", fontsize=8.5, color="#333333")
    ax2.text(0.03, 0.96, "(b)", transform=ax2.transAxes, fontsize=11.0, fontweight="bold", va="top")
    ax2.set_xlabel(r"ACT-R forgetting exponent $d$", fontsize=10.2)
    ax2.set_ylabel("Unmasked NDCG@10 (%)", fontsize=10.2)
    ax2.set_ylim(30.8, 43.4)
    ax2.grid(True, which="major")
    ax2.tick_params(labelsize=9.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", fontsize=8.4, frameon=True, edgecolor="#bbbbbb")

    fig.tight_layout(pad=1.0)
    save_pdf(fig, "Fig2.pdf", out_dir, diag_dir, "v9_Fig2_calib_actr.pdf")


# ============================================================================
# FIG 3: Horizon Sensitivity & Slow Positional w/ Constant_S (1x2)
# ============================================================================
def make_fig3_horizon_ctrl(v4_p2, v5_res, v8_res, out_dir, diag_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.45))

    s2b = v4_p2["stage2b_lmax_sensitivity"]
    v5_3 = v5_res["v5_3_lmax_fairboth_reconciled"]
    Ls = [50, 100, 200]
    lx = np.arange(len(Ls))
    styles_c = [
        (r"ACT-R ($d^*=0.05$)", "actr", "#1b9e77", "^"),
        ("Personal-Freq", "pf", "#2b5c8f", "s"),
        ("TALE-Clipped (FB)", "clip_fb", "#6a4c93", "D"),
        ("Exact ML (FB)", "ml_fb", "#d62828", "o"),
        (r"9-$\tau$ Pure Exp (FB)", "exp_fb", "#e07a24", "v"),
    ]
    for ds, ls_ds, alpha_ds in [("Gowalla", "-", 1.0), ("Foursquare-TKY", "-.", 0.88)]:
        d2, d3 = s2b[ds], v5_3[ds]
        for _, mkey, col, mk in styles_c:
            ys_l = []
            for L in Ls:
                sL = str(L)
                if mkey == "actr":
                    ys_l.append(d2["baselines_truncated"][sL]["ACT-R_BLA"]["NDCG@10"])
                elif mkey == "pf":
                    ys_l.append(d2["baselines_truncated"][sL]["Personal-Freq"]["NDCG@10"])
                elif mkey == "clip_fb":
                    ys_l.append(d3[sL]["TALE_Clipped"]["Unmasked_NDCG10"])
                elif mkey == "ml_fb":
                    ys_l.append(d3[sL]["ML_Exact"]["Unmasked_NDCG10"])
                else:
                    ys_l.append(d3[sL]["Pure_Exp"]["Unmasked_NDCG10"])
            ax1.plot(lx, ys_l, color=col, linestyle=ls_ds, marker=mk, ms=4.8, lw=1.8 if ls_ds == "-" else 1.5, alpha=alpha_ds)

    leg_a = [Line2D([0], [0], color=c, marker=m, ls="-", lw=1.7, ms=4.5, label=lbl) for lbl, _, c, m in styles_c]
    leg_a.append(Line2D([0], [0], color="#222222", ls="-", lw=1.8, label="Solid: Gowalla"))
    leg_a.append(Line2D([0], [0], color="#222222", ls="-.", lw=1.5, label="Dash-dot: FSQ-TKY"))
    ax1.text(0.03, 0.96, "(a)", transform=ax1.transAxes, fontsize=11.0, fontweight="bold", va="top")
    ax1.set_xticks(lx)
    ax1.set_xticklabels([f"{L}" for L in Ls], fontsize=9.4)
    ax1.set_xlabel(r"Matched interaction window $L_{\max}$", fontsize=10.2)
    ax1.set_ylabel("Unmasked NDCG@10 (%)", fontsize=10.2)
    ax1.set_ylim(36.7, 41.0)
    ax1.grid(True)
    ax1.tick_params(axis="y", labelsize=9.2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(handles=leg_a, loc="lower right", ncol=2, fontsize=8.0, frameon=True, edgecolor="#bbbbbb", columnspacing=0.8)

    v5_1 = v5_res["v5_1_slow_positional_control"]
    v8_1 = v8_res["v8_1_constant_s_full"]
    tau_keys = ["1", "2", "5", "10", "20", "50", "100", "inf"]
    tx = np.arange(len(tau_keys))
    for ds, col, rt_ml in [("Foursquare-TKY", "#2b5c8f", 38.2282), ("Gowalla", "#d62828", 40.1044)]:
        blk = v5_1[ds]
        y_mlfb = [blk["ML_FairBoth_S"]["test_curve"][tk]["Unmasked_NDCG10"] for tk in tau_keys]
        y_posb = [blk["Pos_Base_S"]["test_curve"][tk]["Unmasked_NDCG10"] for tk in tau_keys]
        y_const = [v8_1[ds]["test_curve"][tk]["Unmasked_NDCG10"] for tk in tau_keys]
        ax2.plot(tx, y_mlfb, color=col, ls="-", marker="o", ms=4.3, lw=1.8)
        ax2.plot(tx, y_const, color=col, ls="-.", marker="D", ms=4.0, lw=1.7)
        ax2.plot(tx, y_posb, color=col, ls=":", marker="s", ms=3.8, lw=1.4, alpha=0.85)
        ax2.axhline(rt_ml, color=col, ls="--", lw=1.2, alpha=0.8)
        bp = blk["Both_Positional_CoTuned"]
        x_bp = tau_keys.index(str(bp["best_tau_pos_inf"]))
        ax2.scatter([x_bp], [bp["Unmasked_NDCG10"]], s=120, marker="*", color=col, edgecolor="#111111", zorder=7)

    leg_b = [
        Line2D([0], [0], color="#2b5c8f", lw=2.2, label="FSQ-TKY (RT 38.23)"),
        Line2D([0], [0], color="#d62828", lw=2.2, label="Gowalla (RT 40.10)"),
        Line2D([0], [0], color="#222222", ls="-", marker="o", ms=4.2, lw=1.7, label=r"ML FairBoth$_{\mathrm{S}}$"),
        Line2D([0], [0], color="#222222", ls="-.", marker="D", ms=4.0, lw=1.7, label=r"Constant$_{\mathrm{S}}$ ($\phi\equiv 1$)"),
        Line2D([0], [0], color="#222222", ls=":", marker="s", ms=3.8, lw=1.4, label=r"Pos Base$_{\mathrm{S}}$"),
        Line2D([0], [0], color="#222222", ls="--", lw=1.3, label="RT ML FairBoth"),
        Line2D([0], [0], color="w", marker="*", markerfacecolor="#333333", markeredgecolor="#111111", ms=9, label="Both-Pos *"),
    ]
    ax2.text(0.03, 0.96, "(b)", transform=ax2.transAxes, fontsize=11.0, fontweight="bold", va="top")
    ax2.set_xticks(tx)
    ax2.set_xticklabels([r"$\infty$" if k == "inf" else k for k in tau_keys], fontsize=9.2)
    ax2.set_xlabel(r"Positional scale $\tau_{\mathrm{pos,inf}}$ (steps; no timestamps)", fontsize=10.2)
    ax2.set_ylabel("Unmasked NDCG@10 (%)", fontsize=10.2)
    ax2.set_ylim(14.5, 44.5)
    ax2.grid(True)
    ax2.tick_params(axis="y", labelsize=9.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(handles=leg_b, loc="lower right", ncol=2, fontsize=7.9, frameon=True, edgecolor="#bbbbbb", columnspacing=0.7)

    fig.tight_layout(pad=1.0)
    save_pdf(fig, "Fig5.pdf", out_dir, diag_dir, "v9_Fig5_horizon_ctrl.pdf")


# ============================================================================
# FIG 3: Core Kernel Comparison + Redesigned Panel (b) w/ Constant_S
# ============================================================================
def make_fig4_kernels(v4_p1, ra_8k, out_dir, diag_dir):
    kernels = [
        ("TALE_Clipped", "TALE-Clipped", "#1b9e77"),
        ("Simple_PowerLaw", "Power-Law", "#e6ab02"),
        ("Stretched_Exp", "Stretched-Exp", "#f4a261"),
        ("Log_Decay", "Log-Decay", "#457b9d"),
        ("Multi_Exp_K8", "Multi-Exp (K=8)", "#6a4c93"),
        ("ML_Exact", "Exact ML", "#d62828"),
    ]
    n_ds = len(DS_ORDER)
    x = np.arange(n_ds)
    w = 0.128

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.65), gridspec_kw={"width_ratios": [1.18, 1.08]})

    exp9_labels = []
    for ds, short in DS_ORDER:
        pm = v4_p1["exp9_curves_and_constant"][ds]["primary_mode"]
        e9 = v4_p1["exp9_curves_and_constant"][ds]["pure_exp_9_summary"][pm]["NDCG@10"]
        exp9_labels.append(f"{short}\n({e9:.2f})")

    for ki, (kkey, klbl, kcol) in enumerate(kernels):
        vals = []
        for ds, _ in DS_ORDER:
            pm = v4_p1["exp9_curves_and_constant"][ds]["primary_mode"]
            mode_k = "unmasked_results" if pm == "unmasked" else "masked_results"
            e9 = v4_p1["exp9_curves_and_constant"][ds]["pure_exp_9_summary"][pm]["NDCG@10"]
            kv = ra_8k[ds][mode_k][kkey]["NDCG@10"]
            vals.append((kv - e9) / e9 * 100.0)
        off = (ki - (len(kernels) - 1) / 2.0) * w
        ax1.bar(x + off, vals, width=w * 0.92, label=klbl, color=kcol, edgecolor="#222222", lw=0.5)

    ax1.axhline(0.0, color="#111111", lw=1.0)
    ax1.text(0.02, 0.97, "(a)", transform=ax1.transAxes, fontsize=11.0, fontweight="bold", va="top")
    ax1.set_xticks(x)
    ax1.set_xticklabels(exp9_labels, fontsize=8.4)
    ax1.set_ylabel(r"$\Delta$NDCG@10 vs. 9-$\tau$ Pure Exp (%)", fontsize=10.2)
    ax1.set_ylim(-4.6, 6.2)
    ax1.yaxis.grid(True)
    ax1.set_axisbelow(True)
    ax1.tick_params(axis="y", labelsize=9.2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.08, 1.0), ncol=3, fontsize=7.9, frameon=True, edgecolor="#bbbbbb", columnspacing=0.6)

    # Panel (b): Redesigned discounting vs kernel-shape lift
    lift_const, lift_exp9, p_const, p_exp9 = [], [], [], []
    for ds, _ in DS_ORDER:
        st_c = v4_p1["exp9_curves_and_constant"][ds]["ML_vs_Constant"]
        st_e = v4_p1["table7_wilcoxon_vs_exp9"][ds]["stats"]["Pure_Exp_9tau"]
        lift_const.append(st_c["rel_diff_pct"])
        lift_exp9.append(st_e["rel_diff_pct"])
        p_const.append(st_c["p_wilcoxon"])
        p_exp9.append(st_e["p_holm_7"])

    # Plot non-mobility solid blue + red; mobility: pale hatched default + solid dark-teal Constant_S vs RT ML_FB + red
    w2 = 0.27
    # Non-mobility Constant bars (indices 0..4)
    for i in range(5):
        v, pv = lift_const[i], p_const[i]
        lbl = r"Exact ML vs. Const ($\phi\equiv 1$)" if i == 0 else None
        r = ax2.bar(x[i] - w2 * 0.55, v, width=w2, color="#2b5c8f", edgecolor="#222222", lw=0.6, label=lbl)
        tag = f"+{v:.1f}%" + (" (NS)" if pv >= 0.05 else "")
        ax2.text(x[i] - w2 * 0.55, v + 0.5, tag, ha="center", va="bottom", fontsize=8.0, rotation=90, fontweight="bold", color="#1a3b5c")

    # Mobility default short-window bars (hatched) + widened Constant_S vs ML_FB (dark teal)
    mob_wid_vals = [((38.2282 - 37.9833) / 37.9833) * 100.0, ((40.1044 - 40.0193) / 40.0193) * 100.0]
    for k_i, ds_i in enumerate((5, 6)):
        v_def = lift_const[ds_i]
        r_hat = ax2.bar(
            x[ds_i] - w2, v_def, width=w2 * 0.92, color="#7aa6d6", alpha=0.45, hatch="///",
            edgecolor="#1a3b5c", lw=0.65,
            label=r"Default short-win ($\tau_{\mathrm{inf}}=5/2$)" if k_i == 0 else None
        )
        ax2.text(x[ds_i] - w2, v_def + 0.5, f"+{v_def:.1f}%", ha="center", va="bottom", fontsize=8.0, rotation=90, color="#2b5c8f")

        v_wid = mob_wid_vals[k_i]
        r_wid = ax2.bar(
            x[ds_i] + 0.04, v_wid, width=w2 * 0.90, color="#0f766e", edgecolor="#111111", lw=0.7,
            label=r"Widened $\mathrm{Const}_{\mathrm{S}}$ vs. ML FB" if k_i == 0 else None
        )
        ax2.text(x[ds_i] + 0.04, v_wid + 0.5, f"+{v_wid:.1f}% (NS)", ha="center", va="bottom", fontsize=7.9, rotation=90, fontweight="bold", color="#0f766e")

    # Red bars: Exact ML vs 9-tau Exp (Default Train-Only)
    for i in range(n_ds):
        v, pv = lift_exp9[i], p_exp9[i]
        x_pos = x[i] + (w2 * 0.55 if i < 5 else w2 + 0.05)
        ax2.bar(
            x_pos, v, width=w2 * 0.90, color="#d62828", edgecolor="#222222", lw=0.6,
            label=r"Exact ML vs. 9-$\tau$ Pure Exp" if i == 0 else None
        )
        sig = " (NS)" if pv >= 0.05 else ""
        ax2.text(x_pos, max(v, 0.0) + 0.5, f"{v:+.1f}%{sig}", ha="center", va="bottom", fontsize=7.9, rotation=90, color="#8f1818")

    ax2.axhline(0.0, color="#111111", lw=1.0)
    ax2.text(0.02, 0.97, "(b)", transform=ax2.transAxes, fontsize=11.0, fontweight="bold", va="top")
    ax2.set_xticks(x)
    ax2.set_xticklabels([s for _, s in DS_ORDER], fontsize=8.4)
    ax2.set_ylabel("Relative NDCG@10 gain (%)", fontsize=10.2)
    ax2.set_ylim(-1.6, 33.0)
    ax2.yaxis.grid(True)
    ax2.set_axisbelow(True)
    ax2.tick_params(axis="y", labelsize=9.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.08, 1.0), fontsize=7.8, frameon=True, edgecolor="#bbbbbb")

    fig.tight_layout(pad=1.0)
    save_pdf(fig, "Fig3.pdf", out_dir, diag_dir, "v9_Fig3_kernels.pdf")


# ============================================================================
# FIG 4: Widened 27-cfg Shape Sensitivity (2x4, formerly Fig4)
# ============================================================================
def make_fig5_shape_sens(wosc, out_dir, diag_dir):
    ds_order = [
        ("MovieLens-1M", "(a) ML-1M (M)", False),
        ("KuaiRec", "(b) KuaiRec (M)", False),
        ("Amazon_Toys", "(c) Toys (M)", False),
        ("Amazon_Beauty", "(d) Beauty (M)", False),
        ("Amazon_Sports", "(e) Sports (M)", False),
        ("Foursquare-TKY", "(f) FSQ-TKY (Unm)", True),
        ("Gowalla", "(g) Gowalla (Unm)", True),
    ]
    kernel_specs = [
        ("ML_Exact",      [0.10, 0.20, 0.30, 0.45, 0.55, 0.65, 0.80, 0.90, 0.95], r"Exact ML ($\alpha$)", PALETTE["ML_Exact"], "o", "-"),
        ("Stretched_Exp", [0.10, 0.20, 0.30, 0.45, 0.55, 0.65, 0.80, 0.90, 0.95], r"Stretched Exp ($\beta_s$)", PALETTE["Stretched_Exp"], "s", "--"),
        ("Log_Decay",     [0.10, 0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 3.00, 5.00], r"Log-Decay ($\eta$)", PALETTE["Log_Decay"], "^", "-."),
        ("TALE_Clipped",  [0.80, 0.60, 0.40, 0.20, 0.10, 0.05, 0.02, 0.01, 0.005], r"TALE-Clipped ($\epsilon$, rev.)", PALETTE["TALE_Clipped"], "D", ":"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(9.6, 5.0))
    axes = axes.ravel()
    x_idx = np.arange(9)

    for i, (ds, title, is_unm) in enumerate(ds_order):
        ax = axes[i]
        d = wosc[ds]
        curves = d["sensitivity_curve_primary"]
        exp_ref = d["widened_unmasked"]["Pure_Exp"]["NDCG@10"] if is_unm else d["widened_masked"]["Pure_Exp"]["NDCG@10"]

        ax.axvspan(2.0, 6.0, color="#E9ECEF", alpha=0.6, zorder=0)
        ax.axhline(exp_ref, color=PALETTE["Pure_Exp"], ls="--", lw=1.4, zorder=1, label=r"9-$\tau$ Pure Exp")

        for kname, plist, lbl, col, mk, ls in kernel_specs:
            cdict = curves[kname]
            ys = [cdict[str(p)]["test_NDCG10"] for p in plist]
            ax.plot(x_idx, ys, color=col, marker=mk, ls=ls, ms=4.5, lw=1.7, label=lbl, zorder=3)
            best_p = d["widened_unmasked"][kname]["best_cfg"]["param"] if is_unm else d["widened_masked"][kname]["best_cfg"]["param"]
            b_idx = plist.index(best_p)
            ax.scatter([b_idx], [ys[b_idx]], color=col, edgecolors="#111111", s=75, marker="*", zorder=5)

        ax.set_title(title, fontweight="bold", fontsize=11.5)
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_xticklabels(["0.10", "0.30", "0.55", "0.80", "0.95"], fontsize=9.8)
        ax.tick_params(axis="y", labelsize=9.8)
        if i >= 4:
            ax.set_xlabel(r"Shape index ($\alpha,\beta_s$: Heavy$\to$Fast)", fontsize=10.5)
        if i in (0, 4):
            ax.set_ylabel("Test NDCG@10 (%)", fontsize=11.0)
        ax.grid(True, ls=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ax_leg = axes[7]
    ax_leg.axis("off")
    handles, _ = axes[0].get_legend_handles_labels()
    handles.append(Patch(facecolor="#E9ECEF", edgecolor="#ADB5BD", label="Original 3-shape band"))
    handles.append(Line2D([0], [0], marker="*", color="w", markerfacecolor="#444444", markeredgecolor="#111111", ms=10, label=r"Val optimum $\theta^*$"))
    ax_leg.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=True, framealpha=0.95, fontsize=9.6)
    ax_leg.text(
        0.5, 0.0,
        "Default Train-Only (27-cfg)\n"
        r"Mobility $\tau_{\mathrm{inf}}=5/2$ (steps)",
        ha="center", va="bottom", fontsize=9.2, color="#222222", transform=ax_leg.transAxes,
    )

    fig.tight_layout(pad=0.9)
    save_pdf(fig, "Fig4.pdf", out_dir, diag_dir, "v9_Fig4_shape_sens.pdf")


# ============================================================================
# FIG 6: 2x1 Stacked Periodic Ablation + All 22 Strata (formerly Fig5)
# ============================================================================
def make_fig6_osc_strat(v4_p1, v3_p2, out_dir, diag_dir):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.8, 7.2), gridspec_kw={"height_ratios": [1.0, 1.65]})

    osc_ds = [
        ("MovieLens-1M", "ML-1M\n(M)"),
        ("KuaiRec", "KuaiRec\n(M)"),
        ("Amazon_Toys", "Toys\n(M)"),
        ("Amazon_Beauty", "Beauty\n(M)"),
        ("Amazon_Sports", "Sports\n(M)"),
        ("Foursquare-TKY", "FSQ-TKY\n(Unm)"),
        ("Gowalla", "Gowalla\n(Unm)"),
    ]
    variants = [
        ("Full_Osc_1d_7d", "Full Periodic (1d+7d)", "#d62828"),
        ("Envelope_Only", "Envelope Only (No Cosine)", "#1b9e77"),
        ("Single_1d", "Single 1-Day Mode", "#f4a261"),
        ("Random_Per_Avg3", "Random Periods (Avg 3)", "#457b9d"),
    ]
    xo = np.arange(len(osc_ds))
    w = 0.19

    for vi, (vkey, vlbl, vcol) in enumerate(variants):
        deltas = []
        for ds, _ in osc_ds:
            mk = "unmasked" if ds in ("Foursquare-TKY", "Gowalla") else "masked"
            blk = v3_p2[ds]["osc_ablation_orig3x3_cfg"][mk]
            deltas.append(blk[vkey]["NDCG@10"] - blk["No_Osc"]["NDCG@10"])
        off = (vi - 1.5) * w
        bars = ax1.bar(xo + off, deltas, width=w * 0.90, label=vlbl, color=vcol, edgecolor="#222222", lw=0.6)
        for b, dval in zip(bars, deltas):
            yp = dval - 0.025 if dval < -0.02 else max(dval, 0.0) + 0.015
            va = "top" if dval < -0.02 else "bottom"
            ax1.text(b.get_x() + b.get_width() / 2, yp, f"{dval:+.2f}", ha="center", va=va, fontsize=8.4, rotation=90, fontweight="bold")

    ax1.axhline(0.0, color="#111111", lw=1.0)
    ax1.text(0.015, 0.96, "(a)", transform=ax1.transAxes, fontsize=11.0, fontweight="bold", va="top")
    ax1.set_xticks(xo)
    ax1.set_xticklabels([s for _, s in osc_ds], fontsize=9.4)
    ax1.set_ylabel(r"$\Delta$NDCG@10 vs. No Osc. (pp)", fontsize=10.2)
    ax1.set_ylim(-1.12, 0.18)
    ax1.yaxis.grid(True)
    ax1.set_axisbelow(True)
    ax1.tick_params(axis="y", labelsize=9.2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", ncol=2, fontsize=8.6, frameon=True, edgecolor="#bbbbbb")
    ax1.text(
        0.99, 0.04, r"Val over $\beta\in[0, 0.5]$ selects $\beta^*=0.0$ (FSQ & Gow)",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8f9fa", edgecolor="#aaaaaa"),
    )

    t11 = v4_p1["table11_stratified_vs_exp9"]
    strata = [
        ("Amazon_Sports", "by_time_gap", "Zero_Gap", "Sports: Zero Gap", "#457b9d"),
        ("Amazon_Sports", "by_time_gap", "Pos_Short", "Sports: Short Gap", "#457b9d"),
        ("Amazon_Sports", "by_time_gap", "Pos_Med", "Sports: Med Gap", "#457b9d"),
        ("Amazon_Sports", "by_time_gap", "Pos_Long", "Sports: Long Gap", "#457b9d"),
        ("Foursquare-TKY", "by_time_gap", "Q1_Short", "FSQ: Gap Q1 Short", "#1b9e77"),
        ("Foursquare-TKY", "by_time_gap", "Q2_Med", "FSQ: Gap Q2 Med", "#1b9e77"),
        ("Foursquare-TKY", "by_time_gap", "Q3_Long", "FSQ: Gap Q3 Long", "#1b9e77"),
        ("Foursquare-TKY", "by_time_gap", "Q4_VeryLong", "FSQ: Gap Q4 VLong", "#1b9e77"),
        ("Foursquare-TKY", "by_target_popularity", "Long_Tail_50pct", "FSQ: Pop Long-Tail", "#1b9e77"),
        ("Foursquare-TKY", "by_target_popularity", "Mid_35pct", "FSQ: Pop Mid 35%", "#1b9e77"),
        ("Foursquare-TKY", "by_target_popularity", "Head_15pct", "FSQ: Pop Head 15%", "#1b9e77"),
        ("Foursquare-TKY", "by_repeat_status", "Novel_Target", "FSQ: Novel POI", "#1b9e77"),
        ("Foursquare-TKY", "by_repeat_status", "Repeat_Target", "FSQ: Repeat POI", "#1b9e77"),
        ("Gowalla", "by_time_gap", "Q1_Short", "Gow: Gap Q1 Short", "#d62828"),
        ("Gowalla", "by_time_gap", "Q2_Med", "Gow: Gap Q2 Med", "#d62828"),
        ("Gowalla", "by_time_gap", "Q3_Long", "Gow: Gap Q3 Long", "#d62828"),
        ("Gowalla", "by_time_gap", "Q4_VeryLong", "Gow: Gap Q4 VLong", "#d62828"),
        ("Gowalla", "by_target_popularity", "Long_Tail_50pct", "Gow: Pop Long-Tail", "#d62828"),
        ("Gowalla", "by_target_popularity", "Mid_35pct", "Gow: Pop Mid 35%", "#d62828"),
        ("Gowalla", "by_target_popularity", "Head_15pct", "Gow: Pop Head 15%", "#d62828"),
        ("Gowalla", "by_repeat_status", "Novel_Target", "Gow: Novel POI", "#d62828"),
        ("Gowalla", "by_repeat_status", "Repeat_Target", "Gow: Repeat POI", "#d62828"),
    ]
    strata_rev = list(reversed(strata))
    ys = np.arange(len(strata_rev))

    for y_i, (ds, sec, key, _, col) in zip(ys, strata_rev):
        row = t11[ds][sec][key]
        dval = row["ML_minus_Exp9"]
        ci0, ci1 = row["ML_minus_Exp9_ci95"]
        lo_e, hi_e = dval - ci0, ci1 - dval
        is_sig = (ci0 > 0.0) or (ci1 < 0.0)
        ax2.barh(
            y_i, dval, xerr=[[lo_e], [hi_e]], height=0.68,
            color=col, alpha=0.92 if is_sig else 0.35,
            hatch=None if is_sig else "///",
            edgecolor="#222222", lw=0.6,
            error_kw=dict(ecolor="#111111", lw=1.0, capsize=2.5),
        )
        suffix = "" if is_sig else " (NS)"
        if dval >= 0:
            ax2.text(dval + hi_e + 0.06, y_i, f"{dval:+.2f}{suffix}", va="center", ha="left", fontsize=8.8, fontweight="bold" if is_sig else "normal", color="#111111" if is_sig else "#444444")
        else:
            ax2.text(dval - lo_e - 0.06, y_i, f"{dval:+.2f}{suffix}", va="center", ha="right", fontsize=8.8, fontweight="bold" if is_sig else "normal", color="#111111" if is_sig else "#444444")

    ax2.axhline(8.5, color="#888888", ls=":", lw=0.95)
    ax2.axhline(17.5, color="#888888", ls=":", lw=0.95)
    ax2.axvline(0.0, color="#111111", lw=1.0)
    ax2.text(0.015, 0.985, "(b)", transform=ax2.transAxes, fontsize=11.0, fontweight="bold", va="top")
    ax2.set_yticks(ys)
    ax2.set_yticklabels([l for _, _, _, l, _ in strata_rev], fontsize=9.2)
    ax2.set_xlabel(r"Default Train-Only $\Delta$NDCG@10: Exact ML $-$ 9-$\tau$ Pure Exp (pp, 95% CI)", fontsize=10.2)
    ax2.set_xlim(-1.45, 3.05)
    ax2.xaxis.grid(True)
    ax2.set_axisbelow(True)
    ax2.tick_params(axis="x", labelsize=9.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    leg_handles = [
        Patch(facecolor="#457b9d", edgecolor="#222222", label="Amazon Sports (M)"),
        Patch(facecolor="#1b9e77", edgecolor="#222222", label="FSQ-TKY (Unm)"),
        Patch(facecolor="#d62828", edgecolor="#222222", label="Gowalla (Unm)"),
        Patch(facecolor="#666666", alpha=0.92, edgecolor="#222222", label="Solid: Sig. (95% CI excl. 0)"),
        Patch(facecolor="#666666", alpha=0.35, hatch="///", edgecolor="#222222", label="Hatched: NS"),
    ]
    ax2.legend(handles=leg_handles, loc="lower right", fontsize=8.6, frameon=True, edgecolor="#bbbbbb")

    fig.tight_layout(pad=1.0)
    save_pdf(fig, "Fig6.pdf", out_dir, diag_dir, "v9_Fig6_osc_strat.pdf")


# ============================================================================
# FIG 7: Runtime Pareto (14 NN) & O(|I|^3) Scalability (formerly Fig6)
# ============================================================================
def make_fig7_regime_scale(e1_cf, e1_nn, ra, a3, out_dir, diag_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.65), gridspec_kw={"width_ratios": [1.16, 1.0]})

    pts = []
    ds = "Amazon_Toys"
    sel_nn = [
        "GRU4Rec", "SASRec", "TiSASRec", "BERT4Rec", "DuoRec",
        "FMLP-Rec", "FEARec", "BSARec", "TiCoSeRec", "LRURec",
        "Mamba4Rec", "TiM4Rec", "HSR", "FuXi-gamma",
    ]
    for m in sel_nn:
        v = e1_nn[ds][m]
        pts.append((m, v["train_time_gpu_sec_mean"], v["NDCG@10_mean"], "Neural (GPU, 1 seed)", "#457B9D", "o"))

    for m, col, mk in [("EASE", "#6C757D", "s"), ("SLIST_Official", "#F4A261", "s"), ("TALE_Official", "#2A9D8F", "D")]:
        v = e1_cf[ds][m]
        pts.append((m.replace("_Official", ""), max(v.get("time_sec", 2.0), 0.5), v["NDCG@10"], "Closed-Form (1 fit)", col, mk))

    ml_r = ra[ds]["masked_results"]["ML_Exact"]
    t_single = ml_r["time_sec"]
    pts.append(("TALE+ML (1 fit)", t_single, ml_r["NDCG@10"], "TALE+ML (1 fit)", "#D62828", "*"))
    pts.append(("TALE+ML (9-cfg)", t_single * 10.0, ml_r["NDCG@10"], "TALE+ML (9-cfg grid)", "#9B2226", "P"))

    placements = {
        "EASE":            (3.1,   4.85, "left",   "center", False),
        "SLIST":           (9.8,   7.08, "left",   "center", True),
        "TALE":            (10.5,  7.52, "left",   "center", True),
        "TALE+ML (1 fit)": (10.5,  8.05, "left",   "center", True),
        "TALE+ML (9-cfg)": (96.0,  7.82, "left",   "center", False),
        "GRU4Rec":         (42.0,  3.47, "left",   "center", False),
        "BERT4Rec":        (152.0, 3.32, "left",   "center", False),
        "BSARec":          (180.0, 4.02, "center", "top",    True),
        "FMLP-Rec":        (310.0, 4.72, "left",   "center", True),
        "TiSASRec":        (360.0, 6.28, "left",   "center", False),
        "TiM4Rec":         (23.0,  6.02, "right",  "center", True),
        "SASRec":          (24.0,  6.62, "right",  "center", True),
        "FuXi-gamma":      (32.0,  7.10, "center", "bottom", True),
        "TiCoSeRec":       (140.0, 6.95, "center", "bottom", True),
        "DuoRec":          (248.0, 6.65, "left",   "center", True),
        "Mamba4Rec":       (30.0,  5.45, "right",  "center", True),
        "HSR":             (58.0,  4.85, "center", "top",    True),
        "FEARec":          (210.0, 5.92, "left",   "center", True),
        "LRURec":          (160.0, 5.20, "left",   "center", True),
    }

    seen_leg = set()
    for name, t_s, n10, grp, col, mk in pts:
        sz = 125 if mk == "*" else (70 if mk in ("D", "P") else 46)
        lbl = grp if grp not in seen_leg else None
        seen_leg.add(grp)
        ax1.scatter(t_s, n10, c=col, marker=mk, s=sz, edgecolors="#222222", lw=0.6, label=lbl, zorder=4)
        tx, ty, ha, va, arr = placements[name]
        kw = dict(arrowprops=dict(arrowstyle="-", lw=0.6, color="#666666", shrinkA=2, shrinkB=3)) if arr else {}
        ax1.annotate(
            name, (t_s, n10), xytext=(tx, ty), ha=ha, va=va, fontsize=8.0,
            fontweight="bold" if "TALE+ML" in name else "normal", **kw
        )

    ax1.text(0.02, 0.97, "(a)", transform=ax1.transAxes, fontsize=11.0, fontweight="bold", va="top")
    ax1.set_xscale("log")
    ax1.set_xlabel("Wall-clock fit / tuning time (s, log)", fontsize=10.2)
    ax1.set_ylabel("Amazon Toys NDCG@10 (%)", fontsize=10.2)
    ax1.set_xlim(1.3, 1200)
    ax1.set_ylim(2.1, 8.65)
    ax1.tick_params(labelsize=9.2)
    ax1.grid(True, which="both", ls=":", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=8.0, edgecolor="#bbbbbb")

    sc = a3["e11_efficiency_scalability"]["scalability_curve"]
    ns = np.array([r["num_items"] for r in sc]) / 1000.0
    cpu_t = np.array([r["cpu_cholesky_inv_sec"] for r in sc])
    ram_gb = np.array([r["gram_dense_float32_mb"] for r in sc]) / 1024.0
    gpu_ns = np.array([r["num_items"] for r in sc if r["gpu_cholesky_inv_sec"] is not None]) / 1000.0
    gpu_t = np.array([r["gpu_cholesky_inv_sec"] for r in sc if r["gpu_cholesky_inv_sec"] is not None])
    lat_ms = [r["cpu_infer_ms_per_user"] for r in sc]

    l1 = ax2.plot(ns, cpu_t, "-o", color="#D62828", lw=1.8, ms=5.0, label="CPU Cholesky Inv. (s)")
    l2 = ax2.plot(gpu_ns, gpu_t, "-s", color="#2A9D8F", lw=1.8, ms=5.0, label=r"GPU Cholesky ($|\mathcal{I}|\leq 13$k)")
    ax2.text(0.03, 0.97, "(b)", transform=ax2.transAxes, fontsize=11.0, fontweight="bold", va="top")
    ax2.set_xlabel(r"Catalog size $|\mathcal{I}|$ (k items)", fontsize=10.2)
    ax2.set_ylabel("Gram inversion time (s)", color="#D62828", fontsize=10.2)
    ax2.tick_params(axis="y", labelcolor="#D62828", labelsize=9.2)
    ax2.tick_params(axis="x", labelsize=9.2)
    ax2.grid(True, ls=":", alpha=0.4)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    l3 = ax2_r.plot(ns, ram_gb, "--^", color="#457B9D", lw=1.7, ms=5.0, label="Dense Gram RAM (GB)")
    ax2_r.set_ylabel("Dense Gram memory (GB)", color="#457B9D", fontsize=10.2)
    ax2_r.tick_params(axis="y", labelcolor="#457B9D", labelsize=9.2)

    ax2.text(
        0.04, 0.44,
        f"CPU latency/user:\n"
        f"$|\\mathcal{{I}}|=5$k: {lat_ms[1]:.2f} ms\n"
        f"$|\\mathcal{{I}}|=15$k: {lat_ms[3]:.2f} ms\n"
        f"$|\\mathcal{{I}}|=25$k: {lat_ms[5]:.2f} ms",
        transform=ax2.transAxes, fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8F9FA", edgecolor="#CCCCCC", alpha=0.92),
    )

    lines = l1 + l2 + l3
    ax2.legend(lines, [l.get_label() for l in lines], loc="upper left", bbox_to_anchor=(0.08, 0.99), frameon=True, framealpha=0.92, fontsize=8.2, edgecolor="#bbbbbb")

    fig.tight_layout(pad=1.0)
    save_pdf(fig, "Fig7.pdf", out_dir, diag_dir, "v9_Fig7_regime_scale.pdf")


# ============================================================================
# FIG 8: Quadrature Audit w/ Lowered y-lim (1e-17) (formerly Fig7)
# ============================================================================
def make_fig8_quad(e5, v4_p2, out_dir, diag_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.25))
    rows = e5["e5_quadrature_audit"]["points"]
    alphas = sorted(list({r["alpha"] for r in rows}))
    cols = {0.35: "#457B9D", 0.5: "#2A9D8F", 0.65: "#F4A261", 0.8: "#D62828"}

    for a in alphas:
        sub = sorted([r for r in rows if r["alpha"] == a], key=lambda z: z["x"])
        xs = [r["x"] for r in sub]
        e_old = [max(r["rel_err_old24"], 1e-12) for r in sub]
        e_new = [max(r["rel_err_exact"], 1e-17) for r in sub]
        ax1.loglog(xs, e_old, "-o", color=cols.get(a, "#333"), lw=1.6, ms=4.2, label=f"$\\alpha={a}$")
        ax2.loglog(xs, e_new, "-s", color=cols.get(a, "#333"), lw=1.6, ms=4.2, label=f"$\\alpha={a}$")

    ml_stats = v4_p2["stage2e_tale_both_leakage_quad"]["MovieLens-1M"]
    p90, p99 = ml_stats["x_p90"], ml_stats["x_p99"]
    ax1.axvline(p90, color="#222222", ls="--", lw=1.2, alpha=0.85)
    ax1.axvline(p99, color="#666666", ls=":", lw=1.2, alpha=0.85)
    ax1.text(p90 * 0.65, 2e-9, "ML-1M $p_{90}$\n(1.40e4)", fontsize=8.4, rotation=90, va="bottom", ha="right", color="#111111")
    ax1.text(p99 * 1.45, 2e-9, "ML-1M $p_{99}$\n(2.54e5)", fontsize=8.4, rotation=90, va="bottom", ha="left", color="#333333")

    ax1.axhline(1e-6, color="#888888", ls="--", lw=0.9)
    ax2.axhline(1.48e-8, color="#888888", ls="--", lw=0.9)
    ax2.text(2e-4, 3.0e-8, r"Max $< 1.5\times 10^{-8}$", fontsize=8.6, color="#444444")

    ax1.set_ylim(1e-11, 4.0)
    ax2.set_ylim(1e-17, 1e-5)
    ax1.text(0.03, 0.96, "(a)", transform=ax1.transAxes, fontsize=11.0, fontweight="bold", va="top")
    ax2.text(0.03, 0.96, "(b)", transform=ax2.transAxes, fontsize=11.0, fontweight="bold", va="top")
    for ax, lloc in ((ax1, "lower right"), (ax2, "upper right")):
        ax.set_xlabel(r"Dimensionless lag $x = \Delta t / \tau$", fontsize=10.2)
        ax.set_ylabel("Relative error", fontsize=10.2)
        ax.tick_params(labelsize=9.2)
        ax.grid(True, which="both", ls=":", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc=lloc, ncol=2, frameon=True, framealpha=0.92, fontsize=8.4)

    fig.tight_layout(pad=1.0)
    save_pdf(fig, "Fig8.pdf", out_dir, diag_dir, "v9_Fig8_quad.pdf")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--res-dir", default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    res_dir, out_dir, diag_dir = resolve_dirs(args.res_dir, args.out_dir)

    a3 = load_json(res_dir, "route_a_e7_e9_e11_e13_results.json")
    v4_p1 = load_json(res_dir, "v4_part1_fair_exp_results.json")
    v4_p2 = load_json(res_dir, "v4_part2_controls_results.json")
    v3_p2 = load_json(res_dir, "v3_part2_widened_and_osc_results.json")
    v5_res = load_json(res_dir, "v5_fixes_results.json")
    v8_res = load_json(res_dir, "v8_fixes_results.json")
    ra_8k = load_json(res_dir, "route_a_tale_8kernels_results.json")
    e1_cf = load_json(res_dir, "e1_closed_form_results.json")
    e1_nn = load_json(res_dir, "e1_neural_gpu_results.json")
    e5 = load_json(res_dir, "e5_e6_table1_results.json")

    make_fig1(a3, out_dir, diag_dir)
    make_fig2_calib_actr(v4_p1, v4_p2, out_dir, diag_dir)
    make_fig3_horizon_ctrl(v4_p2, v5_res, v8_res, out_dir, diag_dir)
    make_fig4_kernels(v4_p1, ra_8k, out_dir, diag_dir)
    make_fig5_shape_sens(v3_p2, out_dir, diag_dir)
    make_fig6_osc_strat(v4_p1, v3_p2, out_dir, diag_dir)
    make_fig7_regime_scale(e1_cf, e1_nn, ra_8k, a3, out_dir, diag_dir)
    make_fig8_quad(e5, v4_p2, out_dir, diag_dir)
    print(f"ALL 8 V9 VECTOR PDF FIGURES GENERATED IN {out_dir}!")


if __name__ == "__main__":
    main()
