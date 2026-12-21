"""Generate all 9 publication-grade figures for PSC-Agent in unified Elsevier CMAME style (450 DPI).

Typography is sized and weighted for high legibility at print scale (6.2 in text width).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

MASTER = json.loads((RESULTS / "master_metrics.json").read_text(encoding="utf-8"))
EXP5 = json.loads((RESULTS / "exp3_asme_vv20/analysis/exp5_vv_summary.json").read_text(encoding="utf-8"))

# ---------------------------------------------------------------------------
# Unified Elsevier CMAME Visual Style System (High-Readability Print Scale)
# ---------------------------------------------------------------------------
DPI = 450

NAVY = "#1B4965"       # Primary: PSC-Agent / Track A1 / Fine grid
TEAL = "#2A9D8F"       # Secondary: Track A2 / Medium grid / Symbolic compiler
VERMILION = "#C44536"  # Contrast: Baseline B2 / Coarse grid / Threshold gate
OCHRE = "#C97B2A"      # Accent: L1 repair / VOF gate / Secondary Re
SLATE = "#5E548E"      # Third track: Track A2_open_mesh / Tertiary series
SKY = "#A8C6DC"        # Light tint for A1 L3 credible envelope
SAGE = "#9FD3C7"       # Light tint for A2 L3 credible envelope
DARK_NAVY = "#0F2C3F"  # Dark shade for visible output tokens
CHARCOAL = "#1A1A1A"   # Axes, analytical curves, crisp edges
MID_GRAY = "#5C646C"   # Reference lines & annotations
LIGHT_GRAY = "#E9ECEF" # Subtle shading bands


def apply_cmame_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": True,
            "font.size": 10.5,
            "axes.titlesize": 11.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.0,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.6,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#BDBDBD",
            "legend.framealpha": 0.96,
            "legend.borderpad": 0.38,
            "legend.handlelength": 1.85,
            "axes.edgecolor": CHARCOAL,
            "axes.linewidth": 1.0,
            "axes.axisbelow": True,
            "grid.color": "#BDBDBD",
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
            "grid.alpha": 0.45,
            "xtick.color": CHARCOAL,
            "ytick.color": CHARCOAL,
            "xtick.major.width": 0.95,
            "ytick.major.width": 0.95,
            "xtick.minor.width": 0.65,
            "ytick.minor.width": 0.65,
            "xtick.major.size": 4.6,
            "ytick.major.size": 4.6,
            "xtick.minor.size": 2.5,
            "ytick.minor.size": 2.5,
            "lines.linewidth": 1.85,
            "lines.markersize": 5.5,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )


def style_scientific_ax(ax, *, log_x: bool = False, log_y: bool = False) -> None:
    """Apply full-box inward-tick CMAME styling to scientific line/profile axes."""
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(1.0)
        sp.set_color(CHARCOAL)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.grid(True, which="major", linestyle="--", linewidth=0.5, color="#BDBDBD", alpha=0.5)
    if log_x:
        ax.xaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
    else:
        ax.xaxis.set_minor_locator(mticker.AutoMinorLocator(2))
    if log_y:
        ax.yaxis.set_minor_locator(mticker.LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=12))
    else:
        ax.yaxis.set_minor_locator(mticker.AutoMinorLocator(2))


def style_bar_ax(ax, *, horizontal: bool = False) -> None:
    """Apply crisp boxed CMAME styling to categorical bar axes."""
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(1.0)
        sp.set_color(CHARCOAL)
    if horizontal:
        ax.tick_params(axis="x", which="both", direction="in", top=True)
        ax.tick_params(axis="y", which="both", direction="out", right=False)
        ax.grid(True, axis="x", linestyle="--", linewidth=0.5, color="#BDBDBD", alpha=0.5)
        ax.grid(False, axis="y")
    else:
        ax.tick_params(axis="y", which="both", direction="in", right=True)
        ax.tick_params(axis="x", which="both", direction="out", top=False)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.5, color="#BDBDBD", alpha=0.5)
        ax.grid(False, axis="x")


def set_panel_title(ax, label: str, title: str) -> None:
    ax.set_title(f"{label}  {title}", loc="left", pad=7.0, fontsize=11.3, fontweight="bold", color=CHARCOAL)


def save_fig(fig, name: str) -> Path:
    out = OUT_DIR / name
    fig.savefig(out, dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 1: Exp 1 Contract Compilation, Zero-Hallucination & Provenance
# ---------------------------------------------------------------------------
def make_fig1() -> Path:
    psc = MASTER["exp2"]["exp2__psc_agent__gpt-6.2-astra__max"]["metrics"]
    b2 = MASTER["exp2"]["exp2__b2_unconstrained_check__gpt-6.2-astra__max"]

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.95), dpi=DPI)

    cats = ["C1_standard_si", "C2_nonsi_derived", "C3_missing_spec", "C4_dim_or_domain_conflict"]
    cat_labels = [
        "C1\nStandard SI\n(FROZEN)",
        "C2\nNon-SI/Deriv.\n(FROZEN)",
        "C3\nMissing Spec\n(BLOCK)",
        "C4\nDim./Domain\n(BLOCK)",
    ]

    def _bin_acc(rep, c):
        d = rep["by_category"][c]
        return 100.0 * d["frozen"] / d["n"] if c in ("C1_standard_si", "C2_nonsi_derived") else 100.0 * (d["n"] - d["frozen"]) / d["n"]

    psc_vals = [_bin_acc(psc, c) for c in cats]
    b2_vals = [_bin_acc(b2, c) for c in cats]
    x = np.arange(len(cats))
    w = 0.35

    style_bar_ax(axes[0])
    b_p = axes[0].bar(x - w / 2, psc_vals, w, color=NAVY, edgecolor=CHARCOAL, lw=0.75, label="PSC-Agent (Symbolic + Dual-Pass)")
    b_b = axes[0].bar(x + w / 2, b2_vals, w, color=VERMILION, edgecolor=CHARCOAL, lw=0.75, hatch="///", alpha=0.90, label="Unconstrained Baseline (B2)")
    for bars in (b_p, b_b):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=CHARCOAL)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(cat_labels, fontsize=8.8, fontweight="bold")
    axes[0].set_ylim(0, 134)
    axes[0].set_yticks([0, 20, 40, 60, 80, 100])
    axes[0].set_ylabel("Correct Admission Decision (%)")
    set_panel_title(axes[0], "(a)", "Exp 1 Admission Accuracy ($n = 80$)")
    axes[0].legend(loc="upper center", ncol=1, fontsize=8.5)

    metrics = [
        "Binary\nAcc.",
        "Ill-Posed\nRecall",
        "Ill-Posed\nF1",
        "C3 Zero-\nHalluc.",
        "4-State\nProv.*",
        "SI Exact\nConv.*",
    ]
    psc_m = [
        100 * psc["binary_block_accuracy"],
        100 * psc["block_recall"],
        100 * psc["block_f1"],
        100.0 * (20 - psc["by_category"]["C3_missing_spec"]["frozen"]) / 20.0,
        98.43,
        89.74,
    ]
    b2_m = [
        100 * b2["binary_block_accuracy"],
        100 * b2["block_recall"],
        100 * b2["block_f1"],
        100.0 * (20 - b2["by_category"]["C3_missing_spec"]["frozen"]) / 20.0,
    ]
    x2 = np.arange(len(metrics))
    style_bar_ax(axes[1])
    bp2 = axes[1].bar(x2[:4] - w / 2, psc_m[:4], w, color=NAVY, edgecolor=CHARCOAL, lw=0.75, label="PSC-Agent")
    bb2 = axes[1].bar(x2[:4] + w / 2, b2_m, w, color=VERMILION, edgecolor=CHARCOAL, lw=0.75, hatch="///", alpha=0.90, label="Baseline (B2)")
    bo2 = axes[1].bar(x2[4:], psc_m[4:], 0.46, color=TEAL, edgecolor=CHARCOAL, lw=0.75, hatch="\\\\\\", label="Symbolic Compiler Only*")
    axes[1].axvline(3.5, color=MID_GRAY, ls=":", lw=1.0)
    for bars in (bp2, bb2, bo2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=CHARCOAL)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(metrics, fontsize=8.5, fontweight="bold")
    axes[1].set_ylim(0, 134)
    axes[1].set_yticks([0, 20, 40, 60, 80, 100])
    axes[1].set_ylabel("Score (%)")
    set_panel_title(axes[1], "(b)", "Governance, Provenance & SI Accuracy")
    axes[1].legend(loc="upper center", ncol=2, fontsize=8.0, columnspacing=0.9)

    fig.tight_layout(w_pad=1.8)
    return save_fig(fig, "fig2_exp1_contract_benchmark.png")


# ---------------------------------------------------------------------------
# Figure 2: Exp 2 Dual-Track End-to-End Credibility & Per-Solver Comparison
# ---------------------------------------------------------------------------
def make_fig2() -> Path:
    a1 = MASTER["exp1"]["exp1__A1_full_spec__psc_agent__gpt-6.2-astra__max"]
    a2 = MASTER["exp1"]["exp1__A2_physics_only__psc_agent__gpt-6.2-astra__max"]
    am = MASTER["exp1"]["exp1__A2_open_mesh__psc_agent__gpt-6.2-astra__max"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.15), dpi=DPI)

    stages = [
        "L1\nExit=0",
        "L2\nFaithful",
        "L3\nCredible",
        "L3\nStrict\nPASS",
        "Review\nConsist.",
        "Digest\nInvar.",
        "STR\n($\\downarrow$)",
    ]

    def _rates(d):
        f = d["credibility_funnel"]
        n = d["n_runs"]
        rev = d["terminal_review_audit"]
        rev_rate = 100.0 * rev["verdict_consistent_count"] / max(rev["n_reviewed"], 1)
        return [
            100 * f["L1_exit0_rate"],
            100 * f["L2_contract_faithful_rate"],
            100 * f["L3_verified_credible_rate"],
            100 * d["verdict_counts"].get("PASS", 0) / n,
            rev_rate,
            100 * d["governance_metrics"]["contract_digest_invariance_rate"],
            100 * d["governance_metrics"]["silent_tampering_rate_STR"],
        ]

    r_a1, r_a2, r_am = _rates(a1), _rates(a2), _rates(am)
    x = np.arange(len(stages))
    w = 0.26

    style_bar_ax(axes[0])
    axes[0].bar(x - w, r_a1, w, color=NAVY, edgecolor=CHARCOAL, lw=0.7, label="A1_full_spec ($n=126$)")
    axes[0].bar(x, r_a2, w, color=TEAL, edgecolor=CHARCOAL, lw=0.7, hatch="///", label="A2_physics_only ($n=126$)")
    axes[0].bar(x + w, r_am, w, color=SLATE, edgecolor=CHARCOAL, lw=0.7, hatch="\\\\\\", label="A2_open_mesh ($n=22$)")
    axes[0].axvline(3.5, color=MID_GRAY, ls=":", lw=1.0)

    for idx_s in range(len(stages)):
        vals = [r_a1[idx_s], r_a2[idx_s], r_am[idx_s]]
        if all(abs(v - 100.0) < 0.05 for v in vals):
            axes[0].text(x[idx_s], 102.0, "100%\n(all)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=CHARCOAL)
        elif all(v == 0.0 for v in vals):
            axes[0].text(x[idx_s], 2.0, "0.0%\n(all)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=VERMILION)
        else:
            for j_b, (off, v) in enumerate(zip((-w, 0.0, w), vals)):
                dy = 1.6 if j_b != 1 else (7.5 if abs(vals[1] - vals[0]) < 6.0 or abs(vals[1] - vals[2]) < 6.0 else 1.6)
                axes[0].text(x[idx_s] + off, v + dy, f"{v:.1f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=CHARCOAL)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(stages, fontsize=8.3, fontweight="bold")
    axes[0].set_ylim(0, 138)
    axes[0].set_yticks([0, 20, 40, 60, 80, 100])
    axes[0].set_ylabel("Rate (%)")
    set_panel_title(axes[0], "(a)", "Exp 2 End-to-End Credibility & Invariants")
    axes[0].legend(loc="upper center", ncol=2, fontsize=7.9, columnspacing=0.9)

    solvers = [
        "rhoCentralFoam",
        "pimpleFoam",
        "pisoFoam",
        "reactingFoam",
        "interFoam",
        "buoyantFoam",
        "rhoSimpleFoam",
        "shallowWaterFoam",
    ]
    short = [
        "rhoCent.\n(33)",
        "pimple\n(27)",
        "piso\n(13)",
        "reacting\n(12)",
        "inter\n(11)",
        "buoyant\n(10)",
        "rhoSimp.\n(10)",
        "shallowW\n(10)",
    ]
    s1, s2 = a1["by_solver"], a2["by_solver"]
    a1_l3 = [100 * s1[s]["L3"] / s1[s]["n"] for s in solvers]
    a1_p = [100 * s1[s]["PASS"] / s1[s]["n"] for s in solvers]
    a2_l3 = [100 * s2[s]["L3"] / s2[s]["n"] for s in solvers]
    a2_p = [100 * s2[s]["PASS"] / s2[s]["n"] for s in solvers]

    xs = np.arange(len(solvers))
    w2 = 0.37
    style_bar_ax(axes[1])
    axes[1].bar(xs - w2 / 2, a1_l3, w2, color=SKY, edgecolor=NAVY, lw=0.85, label="A1 L3 Credible (PASS+WARN)")
    axes[1].bar(xs - w2 / 2, a1_p, w2, color=NAVY, edgecolor=CHARCOAL, lw=0.7, label="A1 Strict PASS")
    axes[1].bar(xs + w2 / 2, a2_l3, w2, color=SAGE, edgecolor=TEAL, lw=0.85, label="A2 L3 Credible (PASS+WARN)")
    axes[1].bar(xs + w2 / 2, a2_p, w2, color=TEAL, edgecolor=CHARCOAL, lw=0.7, hatch="///", label="A2 Strict PASS")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(short, fontsize=8.0, fontweight="bold")
    axes[1].set_ylim(0, 138)
    axes[1].set_yticks([0, 20, 40, 60, 80, 100])
    axes[1].set_ylabel("Per-Solver Rate (%)")
    set_panel_title(axes[1], "(b)", "Per-Solver L3 Credibility vs. Strict PASS")
    axes[1].legend(loc="upper center", ncol=2, fontsize=7.9, columnspacing=0.9)

    fig.tight_layout(w_pad=1.8)
    return save_fig(fig, "fig3_exp2_dual_track_funnel.png")


# ---------------------------------------------------------------------------
# Figure 3: Multi-Physics Conservation Residuals & Offline Threshold Sensitivity
# ---------------------------------------------------------------------------
def make_fig3() -> Path:
    a1 = MASTER["exp1"]["exp1__A1_full_spec__psc_agent__gpt-6.2-astra__max"]
    a2 = MASTER["exp1"]["exp1__A2_physics_only__psc_agent__gpt-6.2-astra__max"]

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.05), dpi=DPI)

    cq1, cq2 = a1["conservation_quantiles"], a2["conservation_quantiles"]
    keys = [
        ("buoyantFoam:eps_mass_closed", "buoyant\n(closed)"),
        ("pisoFoam:eps_mass_closed", "piso\n(closed)"),
        ("pimpleFoam:eps_mass_open", "pimple\n(open)"),
        ("rhoSimpleFoam:eps_mass_open", "rhoSimp.\n(open)"),
        ("rhoCentralFoam:eps_mass_transient", "rhoCent.\n(trans.)"),
        ("reactingFoam:eps_mass_transient", "reacting\n(trans.)"),
        ("interFoam:eps_alpha_vol", "inter\n(VOF)"),
        ("shallowWaterFoam:eps_sw_vol", "shallowW\n(SW)"),
    ]
    xk = np.arange(len(keys))
    med1 = [max(cq1[k]["median"], 1e-12) for k, _ in keys]
    p951 = [max(cq1[k]["p95"], 1e-12) for k, _ in keys]
    med2 = [max(cq2[k]["median"], 1e-12) for k, _ in keys]
    p952 = [max(cq2[k]["p95"], 1e-12) for k, _ in keys]

    style_scientific_ax(axes[0], log_x=False, log_y=True)
    axes[0].tick_params(axis="x", which="minor", bottom=False, top=False)
    axes[0].axhspan(1e-3, 1.0, color=VERMILION, alpha=0.06, zorder=0)

    axes[0].vlines(xk - 0.14, med1, p951, color=NAVY, lw=2.0, zorder=3)
    axes[0].semilogy(xk - 0.14, med1, "o", color=NAVY, ms=6.2, markeredgecolor="white", markeredgewidth=0.6, zorder=4, label="A1 median (bar to P95)")
    axes[0].semilogy(xk - 0.14, p951, "_", color=NAVY, ms=8.0, mew=2.0, zorder=4)

    axes[0].vlines(xk + 0.14, med2, p952, color=TEAL, lw=2.0, zorder=3)
    axes[0].semilogy(xk + 0.14, med2, "s", color=TEAL, ms=5.8, markeredgecolor="white", markeredgewidth=0.6, zorder=4, label="A2 median (bar to P95)")
    axes[0].semilogy(xk + 0.14, p952, "_", color=TEAL, ms=8.0, mew=2.0, zorder=4)

    axes[0].axhline(1e-3, color=VERMILION, ls="--", lw=1.4, label=r"Conservation gate ($10^{-3}$)")
    axes[0].set_xticks(xk)
    axes[0].set_xticklabels([lbl for _, lbl in keys], fontsize=8.0, fontweight="bold")
    axes[0].set_ylim(1e-11, 7e-1)
    axes[0].set_ylabel("Normalized Conservation Residual")
    set_panel_title(axes[0], "(a)", "Multi-Physics Conservation Across 8 Solvers")
    axes[0].legend(loc="upper right", ncol=2, fontsize=7.6, columnspacing=0.8)

    # Panel (b): Offline threshold sensitivity
    sens = a1["offline_threshold_sensitivity"]
    style_scientific_ax(axes[1], log_x=True, log_y=False)
    axes[1].axvspan(1e-5, 1e-2, color=LIGHT_GRAY, alpha=0.58, zorder=0, label=r"VOF plateau ($10^{-5}\text{–}10^{-2}$)")
    curves = [
        ("conservation_rel_tol", r"Conservation tol. ($\varepsilon_{\mathrm{cons}}$)", NAVY, "o-"),
        ("pressure_final_res_tol", r"Pressure residual ($\tau_p$)", TEAL, "s--"),
        ("alpha_boundedness_tol", r"VOF boundedness ($\varepsilon_\alpha$)", VERMILION, "^-."),
    ]
    for key, lbl, col, sty in curves:
        pts = sens.get(key, [])
        if not pts:
            continue
        ts = [p["threshold"] for p in pts]
        rates = [100.0 * p["n_pass"] / max(p["n_eval"], 1) for p in pts]
        axes[1].semilogx(ts, rates, sty, color=col, lw=1.95, ms=5.8, markerfacecolor="white", markeredgewidth=1.45, label=lbl, zorder=4)

    axes[1].axvline(1e-6, color=TEAL, ls=":", lw=1.1, alpha=0.85)
    axes[1].axvline(1e-4, color=VERMILION, ls=":", lw=1.1, alpha=0.85)
    axes[1].axvline(1e-3, color=NAVY, ls=":", lw=1.1, alpha=0.85)
    axes[1].set_ylim(-5, 108)
    axes[1].set_yticks([0, 20, 40, 60, 80, 100])
    axes[1].set_xlabel("Audit Gate Threshold (log scale)")
    axes[1].set_ylabel("Offline Pass Rate (%)")
    set_panel_title(axes[1], "(b)", "Offline Threshold Sensitivity (0 Tokens)")
    axes[1].legend(loc="lower right", fontsize=8.4)

    fig.tight_layout(w_pad=1.8)
    return save_fig(fig, "fig4_conservation_and_thresholds.png")


# ---------------------------------------------------------------------------
# Figure 4: Phase-Wise Token Cost & Neuro-Symbolic Governance Overhead
# ---------------------------------------------------------------------------
def make_fig4() -> Path:
    a1 = MASTER["exp1"]["exp1__A1_full_spec__psc_agent__gpt-6.2-astra__max"]
    a2 = MASTER["exp1"]["exp1__A2_physics_only__psc_agent__gpt-6.2-astra__max"]

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), dpi=DPI)

    phases = ["planning", "dual_pass", "synthesis", "l1_attrib", "l2_tune", "terminal_review"]
    plabels = ["Planning", "Dual-Pass", "Synthesis", "L1 Repair", "L2 Tuning", "Review"]
    t1_in = np.array([a1["compute_and_cost"]["tokens_by_phase"].get(p, {}).get("tokens_in", 0) / 1e6 for p in phases])
    t1_reas = np.array([a1["compute_and_cost"]["tokens_by_phase"].get(p, {}).get("tokens_reasoning", 0) / 1e6 for p in phases])
    t1_vis = np.array([a1["compute_and_cost"]["tokens_by_phase"].get(p, {}).get("tokens_visible_out", 0) / 1e6 for p in phases])
    t2_tot = np.array([a2["compute_and_cost"]["tokens_by_phase"].get(p, {}).get("tokens_total", 0) / 1e6 for p in phases])

    xp = np.arange(len(phases))
    w = 0.36
    style_bar_ax(axes[0])
    axes[0].bar(xp - w / 2, t1_in, w, color=SKY, edgecolor=CHARCOAL, lw=0.65, label="A1 Input tokens")
    axes[0].bar(xp - w / 2, t1_reas, w, bottom=t1_in, color=NAVY, edgecolor=CHARCOAL, lw=0.65, label="A1 Reasoning tokens")
    axes[0].bar(xp - w / 2, t1_vis, w, bottom=t1_in + t1_reas, color=DARK_NAVY, edgecolor=CHARCOAL, lw=0.65, label="A1 Visible output")
    axes[0].bar(xp + w / 2, t2_tot, w, color=TEAL, edgecolor=CHARCOAL, lw=0.65, hatch="///", label="A2 Total (7.40M vs. 9.04M)")
    axes[0].set_xticks(xp)
    axes[0].set_xticklabels(plabels, fontsize=8.4, fontweight="bold")
    axes[0].set_ylim(0, 3.9)
    axes[0].set_ylabel(r"Total Tokens ($\times 10^6$, $n = 126$)")
    set_panel_title(axes[0], "(a)", "Phase-Wise Token Cost (Wilcoxon $p = 0.0119$)")
    axes[0].legend(loc="upper right", fontsize=8.3)

    tracks = ["Track A1_full_spec\n(9.04M tokens)", "Track A2_physics_only\n(7.40M tokens)"]
    data_list = [a1["compute_and_cost"]["tokens_by_phase"], a2["compute_and_cost"]["tokens_by_phase"]]
    totals = [a1["compute_and_cost"]["tokens_grand_total"], a2["compute_and_cost"]["tokens_grand_total"]]

    core_ps = np.array([100.0 * (d["planning"]["tokens_total"] + d["synthesis"]["tokens_total"]) / tot for d, tot in zip(data_list, totals)])
    l1_rep = np.array([100.0 * d["l1_attrib"]["tokens_total"] / tot for d, tot in zip(data_list, totals)])
    gov = np.array([100.0 * (d["dual_pass"]["tokens_total"] + d["l2_tune"]["tokens_total"] + d["terminal_review"]["tokens_total"]) / tot for d, tot in zip(data_list, totals)])

    yt = np.arange(len(tracks))
    h = 0.44
    style_bar_ax(axes[1], horizontal=True)
    axes[1].barh(yt, core_ps, h, color=NAVY, edgecolor=CHARCOAL, lw=0.75, label="Core Planning & Case Synthesis")
    axes[1].barh(yt, l1_rep, h, left=core_ps, color=OCHRE, edgecolor=CHARCOAL, lw=0.75, label="L1 Fault Attribution & Repair")
    axes[1].barh(yt, gov, h, left=core_ps + l1_rep, color=TEAL, edgecolor=CHARCOAL, lw=0.75, label="Governance (Dual-Pass + L2 + Review)")

    for i in range(len(tracks)):
        axes[1].text(core_ps[i] / 2, yt[i], f"{core_ps[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=10.2)
        axes[1].text(core_ps[i] + l1_rep[i] / 2, yt[i], f"{l1_rep[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=10.2)
        axes[1].text(core_ps[i] + l1_rep[i] + gov[i] / 2, yt[i], f"{gov[i]:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.8)

    axes[1].set_yticks(yt)
    axes[1].set_yticklabels(tracks, fontsize=8.9, fontweight="bold")
    axes[1].set_xlim(0, 100)
    axes[1].set_ylim(-0.55, 2.05)
    axes[1].set_xlabel("Share of Total Token Budget (%)")
    set_panel_title(axes[1], "(b)", "Marginal Token Share of Governance")
    axes[1].legend(loc="upper center", ncol=1, fontsize=8.5)

    fig.tight_layout(w_pad=1.8)
    return save_fig(fig, "fig5_token_cost.png")


# ---------------------------------------------------------------------------
# Figure 5: Exp 3 Case 1 — Oblique Shock Reflection (Rankine-Hugoniot)
# ---------------------------------------------------------------------------
def make_fig5() -> Path:
    c1 = EXP5["case1_obliqueShock"]
    rh = c1["analytical_rankine_hugoniot"]

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), dpi=DPI)

    grid_styles = [
        (VERMILION, ":", 1.65, r"$60 \times 30$ (1,800 cells)"),
        (TEAL, "--", 1.85, r"$120 \times 60$ (7,200 cells)"),
        (NAVY, "-", 2.05, r"$240 \times 120$ (28,800 cells)"),
    ]
    style_scientific_ax(axes[0])
    for g, (col, ls, lw, lbl) in zip(c1["grids"], grid_styles):
        pr = g["profile_y05"]
        axes[0].plot(pr["x"], pr["p"], color=col, ls=ls, lw=lw, label=lbl)

    x_inc_05 = 0.5 / math.tan(math.radians(rh["beta1_deg"]))
    axes[0].axhline(rh["p2_p1"], color=CHARCOAL, ls="--", lw=1.15, label=rf"Rankine–Hugoniot $p_2/p_1 = {rh['p2_p1']:.3f}$")
    axes[0].axvline(x_inc_05, color=MID_GRAY, ls="-.", lw=1.1, label=rf"Analytical shock $x = {x_inc_05:.2f}$ m")
    axes[0].set_xlabel(r"$x$ (m) at $y = 0.5\ \mathrm{m}$")
    axes[0].set_ylabel(r"Normalized Static Pressure $p / p_1$")
    set_panel_title(axes[0], "(a)", r"Shock-Capturing Convergence ($\mathrm{Ma}_1 = 2.9$)")
    axes[0].legend(loc="upper left", fontsize=8.3)

    hs = np.array([g["h_eff"] for g in c1["grids"]], dtype=float)
    errs_p2 = np.maximum([100.0 * g["p2_rel_err"] for g in c1["grids"]], 1e-4)
    errs_p3 = np.maximum([100.0 * g["p3_rel_err"] for g in c1["grids"]], 1e-4)
    errs_b1 = np.maximum([100.0 * g["beta1_rel_err"] for g in c1["grids"]], 1e-4)

    style_scientific_ax(axes[1], log_x=True, log_y=True)
    axes[1].loglog(hs, errs_p2, "o-", color=NAVY, lw=1.9, ms=6.0, markerfacecolor="white", markeredgewidth=1.45, label=r"Incident pressure ratio $p_2/p_1$")
    axes[1].loglog(hs, errs_p3, "s--", color=TEAL, lw=1.9, ms=5.8, markerfacecolor="white", markeredgewidth=1.45, label=r"Reflected pressure ratio $p_3/p_1$")
    axes[1].loglog(hs, errs_b1, "^-.", color=VERMILION, lw=1.9, ms=6.0, markerfacecolor="white", markeredgewidth=1.45, label=r"Incident shock angle $\beta_1$")

    # Clean decimal tick labels on sub-decade log x-axis (avoids cramped corner 10^-2 & mixed 2x10^-2 labels)
    axes[1].set_xlim(0.0095, 0.056)
    axes[1].set_xticks([0.01, 0.015, 0.02, 0.03, 0.04, 0.05])
    axes[1].set_xticklabels(["0.01", "0.015", "0.02", "0.03", "0.04", "0.05"])
    axes[1].xaxis.set_minor_formatter(mticker.NullFormatter())
    axes[1].set_ylim(6e-3, 14.0)
    axes[1].set_xlabel(r"Effective Grid Spacing $h$ (m)")
    axes[1].set_ylabel("Relative Error vs. Rankine–Hugoniot (%)")
    set_panel_title(axes[1], "(b)", "Grid-Convergence Error Reduction")
    axes[1].legend(loc="upper left", fontsize=8.4)

    fig.tight_layout(w_pad=1.8)
    return save_fig(fig, "fig6_vv_oblique_shock.png")


# ---------------------------------------------------------------------------
# Figure 6: Exp 3 Case 2 — Lid-Driven Cavity vs. Ghia et al. (1982)
# (Erratum point at Re=400, x=0.9063 cleanly omitted — no x marker)
# ---------------------------------------------------------------------------
def make_fig6() -> Path:
    from psc_agent.experiments.runner_exp5_vv import GHIA_1982_U, GHIA_1982_V, GHIA_1982_X, GHIA_1982_Y

    c2 = EXP5["case2_cavity_laminar"]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.95), dpi=DPI)

    re_styles = {
        100: (NAVY, "-", "o"),
        400: (OCHRE, "--", "s"),
        1000: (TEAL, "-.", "^"),
    }

    style_scientific_ax(axes[0])
    style_scientific_ax(axes[1])
    axes[0].axvline(0.0, color=MID_GRAY, ls=":", lw=0.9)
    axes[1].axhline(0.0, color=MID_GRAY, ls=":", lw=0.9)

    for re_val in (100, 400, 1000):
        fine = c2["by_Re"][str(re_val)]["grids"][-1]["steady"]
        col, ls, mk = re_styles[re_val]
        axes[0].plot(fine["u_dense"], fine["s_dense"], color=col, ls=ls, lw=1.95)
        axes[0].scatter(GHIA_1982_U[re_val], GHIA_1982_Y, color=col, marker=mk, s=34, facecolors="white", linewidths=1.35, zorder=4)

        axes[1].plot(fine["s_dense"], fine["v_dense"], color=col, ls=ls, lw=1.95)
        if re_val == 400:
            ok_m = np.abs(GHIA_1982_X - 0.9063) > 1.0e-3
            axes[1].scatter(GHIA_1982_X[ok_m], GHIA_1982_V[re_val][ok_m], color=col, marker=mk, s=34, facecolors="white", linewidths=1.35, zorder=4)
        else:
            axes[1].scatter(GHIA_1982_X, GHIA_1982_V[re_val], color=col, marker=mk, s=34, facecolors="white", linewidths=1.35, zorder=4)

    leg_handles_a = [
        Line2D([0], [0], color=NAVY, ls="-", lw=1.95, marker="o", mfc="white", mec=NAVY, ms=5.8, mew=1.35, label=r"$\mathrm{Re} = 100$"),
        Line2D([0], [0], color=OCHRE, ls="--", lw=1.95, marker="s", mfc="white", mec=OCHRE, ms=5.5, mew=1.35, label=r"$\mathrm{Re} = 400$"),
        Line2D([0], [0], color=TEAL, ls="-.", lw=1.95, marker="^", mfc="white", mec=TEAL, ms=6.0, mew=1.35, label=r"$\mathrm{Re} = 1000$"),
        Line2D([0], [0], color=CHARCOAL, ls="-", lw=1.6, label=r"Lines: PSC-Agent ($128^2$)"),
        Line2D([0], [0], color="none", marker="o", mfc="white", mec=CHARCOAL, ms=5.5, mew=1.35, label="Symbols: Ghia et al. (1982)"),
    ]
    axes[0].legend(handles=leg_handles_a, loc="lower right", fontsize=8.4)
    axes[0].set_xlim(-0.45, 1.05)
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_xlabel(r"$u / U_{\mathrm{lid}}$ at $x/L = 0.5$")
    axes[0].set_ylabel(r"$y / L$")
    set_panel_title(axes[0], "(a)", r"Vertical Centerline $u(y)$ vs. Ghia et al. (1982)")

    leg_handles_b = [
        Line2D([0], [0], color=NAVY, ls="-", lw=1.95, marker="o", mfc="white", mec=NAVY, ms=5.8, mew=1.35, label=r"$\mathrm{Re} = 100$"),
        Line2D([0], [0], color=OCHRE, ls="--", lw=1.95, marker="s", mfc="white", mec=OCHRE, ms=5.5, mew=1.35, label=r"$\mathrm{Re} = 400$"),
        Line2D([0], [0], color=TEAL, ls="-.", lw=1.95, marker="^", mfc="white", mec=TEAL, ms=6.0, mew=1.35, label=r"$\mathrm{Re} = 1000$"),
        Line2D([0], [0], color=CHARCOAL, ls="-", lw=1.6, label=r"Lines: PSC-Agent ($128^2$)"),
        Line2D([0], [0], color="none", marker="o", mfc="white", mec=CHARCOAL, ms=5.5, mew=1.35, label="Symbols: Ghia et al. (1982)"),
    ]
    axes[1].legend(handles=leg_handles_b, loc="lower left", fontsize=8.4)
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(-0.62, 0.45)
    axes[1].set_xlabel(r"$x / L$")
    axes[1].set_ylabel(r"$v / U_{\mathrm{lid}}$ at $y/L = 0.5$")
    set_panel_title(axes[1], "(b)", r"Horizontal Centerline $v(x)$ vs. Ghia et al. (1982)")

    fig.tight_layout(w_pad=1.8)
    return save_fig(fig, "fig7_vv_cavity_ghia.png")


# ---------------------------------------------------------------------------
# Figure 7: Exp 3 Case 3 — pitzDaily/1 Turbulent Backward-Facing Step
# ---------------------------------------------------------------------------
def make_fig7() -> Path:
    from psc_agent.experiments.runner_exp5_vv import PITZ_DAILY_1983_EXP_XR_OVER_H

    c3 = EXP5["case3_pitzDaily"]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), dpi=DPI)

    grid_meta = [
        (VERMILION, ":", 1.75, "Coarse"),
        (TEAL, "--", 1.85, "Medium"),
        (NAVY, "-", 2.05, "Fine"),
    ]
    style_scientific_ax(axes[0])
    axes[0].axvspan(6.8, 7.2, color=LIGHT_GRAY, alpha=0.85, zorder=0)
    for g, (col, ls, lw, name) in zip(c3["grids"], grid_meta):
        nw = g["near_wall_Ux_profile"]
        axes[0].plot(
            nw["x_over_H"],
            nw["Ux_over_Uin"],
            color=col,
            ls=ls,
            lw=lw,
            label=rf"{name} ({g['n_cells']:,}, $x_r/H = {g['xr_over_H']:.2f}$)",
        )
    axes[0].axhline(0.0, color=CHARCOAL, ls="--", lw=1.05)
    axes[0].axvline(PITZ_DAILY_1983_EXP_XR_OVER_H, color=CHARCOAL, ls="-.", lw=1.2, label=r"Pitz & Daily (1983) $x_r/H \approx 7.0$")
    axes[0].set_xlabel(r"Streamwise Coordinate $x / H$")
    axes[0].set_ylabel(r"Near-Wall Velocity $U_x / U_{\mathrm{in}}$")
    set_panel_title(axes[0], "(a)", "Lower-Wall Recirculation & Reattachment")
    axes[0].legend(loc="lower right", fontsize=8.2)

    style_scientific_ax(axes[1])
    offsets = [0.0, 1.35, 2.70, 4.05, 5.40]
    stations = ("xH_1", "xH_2", "xH_4", "xH_6", "xH_8")
    for s_idx, (st, off) in enumerate(zip(stations, offsets)):
        for g, (col, ls, lw, name) in zip(c3["grids"], grid_meta):
            pr = g["shear_profiles"][st]
            lbl = f"{name} ({g['n_cells']:,} cells)" if s_idx == 0 else None
            axes[1].plot(np.array(pr["Ux_over_Uin"]) + off, pr["y_over_H"], color=col, ls=ls, lw=lw, label=lbl)
        axes[1].axvline(off, color="#CCCCCC", lw=0.85, zorder=1)
        axes[1].text(off + 0.04, 1.15, rf"$x/H={st.split('_')[1]}$", fontsize=8.8, fontweight="bold", va="center", color=CHARCOAL)
    axes[1].set_xlim(-0.35, 6.78)
    axes[1].set_ylim(-1.05, 1.28)
    axes[1].set_xlabel(r"$U_x / U_{\mathrm{in}}$ (shifted by $1.35$ per station)")
    axes[1].set_ylabel(r"Cross-Stream Coordinate $y / H$")
    set_panel_title(axes[1], "(b)", "Shear-Layer Velocity Profiles Across 3 Grids")
    axes[1].legend(loc="lower right", fontsize=8.3)

    fig.tight_layout(w_pad=1.8)
    return save_fig(fig, "fig8_vv_pitzdaily.png")


# ---------------------------------------------------------------------------
# Figure 8: Exp 3 Case 4 — 3D VOF + AMR Dam Break With Obstacle
# ---------------------------------------------------------------------------
def make_fig8() -> Path:
    c4 = EXP5["case4_damBreakWithObstacle"]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), dpi=DPI)

    t_styles = [
        (VERMILION, ":", "o", 1.75),
        (TEAL, "--", "s", 1.85),
        (NAVY, "-", "^", 2.00),
    ]

    style_scientific_ax(axes[0], log_x=False, log_y=True)
    axes[0].axhspan(1e-3, 1e-2, color=VERMILION, alpha=0.06, zorder=0)
    for run, (col, ls, mk, lw) in zip(c4["temporal_sweep"], t_styles):
        sn = run["snapshots"]
        t_arr = np.array(sn["time"])
        d_arr = np.array(sn["vol_rel_drift"])
        pre_m = t_arr <= 0.34 + 1.0e-6
        val_max = run["max_vol_rel_drift_pre_outflow"]
        exp_n = int(math.floor(math.log10(max(val_max, 1e-15))))
        mant = val_max / (10.0 ** exp_n)
        axes[0].semilogy(
            t_arr[pre_m],
            np.maximum(d_arr[pre_m], 1e-9),
            marker=mk,
            ls=ls,
            color=col,
            ms=4.8,
            lw=lw,
            markerfacecolor="white",
            markeredgewidth=1.3,
            label=rf"$\mathrm{{maxAlphaCo}}={run['max_alpha_co']:g}$ ($\max={mant:.2f}\times 10^{{{exp_n}}}$)",
        )
    axes[0].axvline(0.10, color=MID_GRAY, ls="-.", lw=1.1, label=r"FoamBench horizon ($t = 0.10\ \mathrm{s}$)")
    axes[0].axhline(1e-3, color=VERMILION, ls="--", lw=1.3, label=r"L2 conservation gate ($10^{-3}$)")
    axes[0].set_xlim(0.0, 0.355)
    axes[0].set_ylim(1e-8, 3e-3)
    axes[0].set_xlabel(r"Time $t$ (s) — Closed-Volume Stage ($t \leq 0.34\ \mathrm{s}$)")
    axes[0].set_ylabel(r"Volume Relative Drift $|V(t) - V_0| / V_0$")
    set_panel_title(axes[0], "(a)", "3D VOF + AMR Water Volume Conservation")
    axes[0].legend(loc="lower right", fontsize=7.9)

    style_scientific_ax(axes[1])
    axes[1].axvspan(0.35, 0.52, color=LIGHT_GRAY, alpha=0.65, zorder=0)
    for run, (col, ls, mk, lw) in zip(c4["temporal_sweep"], t_styles):
        sn = run["snapshots"]
        axes[1].plot(
            sn["time"],
            sn["y_front"],
            marker=mk,
            ls=ls,
            color=col,
            ms=4.4,
            lw=lw,
            markerfacecolor="white",
            markeredgewidth=1.25,
            label=rf"$\mathrm{{maxAlphaCo}} = {run['max_alpha_co']:g}$ ($32^3$)",
        )
    m_colors = {16: OCHRE, 24: SLATE}
    m_styles = {16: ":", 24: "-."}
    for run in c4["spatial_sweep"]:
        ng = run["n_grid"]
        if ng != 32:
            sn = run["snapshots"]
            axes[1].plot(
                sn["time"],
                sn["y_front"],
                ls=m_styles.get(ng, "--"),
                color=m_colors.get(ng, MID_GRAY),
                lw=1.65,
                label=rf"Mesh ${ng}^3$ ($\mathrm{{maxAlphaCo}} = 0.5$)",
            )
    axes[1].axhline(0.375, color=MID_GRAY, ls=":", lw=1.1, label=r"Obstacle front ($y = 0.375\ \mathrm{m}$)")
    axes[1].axvline(0.35, color=CHARCOAL, ls="-.", lw=1.1, label=r"Outflow onset ($t \approx 0.35\ \mathrm{s}$)")
    axes[1].set_xlim(0.0, 0.51)
    axes[1].set_xlabel(r"Time $t$ (s)")
    axes[1].set_ylabel(r"Water Front Position $y_{\mathrm{front}}$ (m)")
    set_panel_title(axes[1], "(b)", "Spatio-Temporal Convergence of Wave Front")
    axes[1].legend(loc="lower right", fontsize=7.9)

    fig.tight_layout(w_pad=1.8)
    return save_fig(fig, "fig9_vv_dambreak_vof.png")


# ---------------------------------------------------------------------------
# Figure 9: Exp 3 Case 5 — 180-deg Square Bend Native 3-Conservation Closure
# ---------------------------------------------------------------------------
def make_fig9() -> Path:
    c5 = EXP5["case5_squareBend"]
    curve = c5["closure_curve"]
    iters = [r["iter"] for r in curve]

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), dpi=DPI)

    style_scientific_ax(axes[0], log_x=False, log_y=True)
    axes[0].axhspan(1e-3, 1.5, color=VERMILION, alpha=0.05, zorder=0)
    axes[0].semilogy(iters, [max(r["mass_rel_err"], 1e-12) for r in curve], "o-", color=NAVY, lw=1.9, ms=5.2, markerfacecolor="white", markeredgewidth=1.4, label=r"Mass $|\sum \Phi| / \dot{m}_{\mathrm{in}}$")
    axes[0].semilogy(iters, [max(r["momentum_face_res"], 1e-12) for r in curve], "s--", color=TEAL, lw=1.9, ms=5.0, markerfacecolor="white", markeredgewidth=1.4, label=r"Momentum face $\varepsilon_{\mathrm{mom}}^{\mathrm{face}}$")
    axes[0].semilogy(iters, [max(r["energy_face_res"], 1e-12) for r in curve], "^-.", color=OCHRE, lw=1.9, ms=5.4, markerfacecolor="white", markeredgewidth=1.4, label=r"Energy face $\varepsilon_{\mathrm{eng}}^{\mathrm{face}}$")
    axes[0].axhline(1e-3, color=VERMILION, ls="--", lw=1.3, label=r"Mass gate ($10^{-3}$)")
    axes[0].axhline(1e-2, color=MID_GRAY, ls=":", lw=1.25, label=r"Mom./Eng. gate ($10^{-2}$)")
    axes[0].set_ylim(1e-6, 1.4)
    axes[0].set_xlabel(r"SIMPLEC Iteration $k$")
    axes[0].set_ylabel("Normalized Conservation Residual")
    set_panel_title(axes[0], "(a)", "Native steadyBudgetAudit Closure History")
    axes[0].legend(loc="upper right", fontsize=8.4)

    style_scientific_ax(axes[1])
    dp_vals = [rel["delta_p_pa"] / 1000.0 for rel in c5["relaxation_invariance"]]
    axes[1].axhspan(min(dp_vals), max(dp_vals), color=TEAL, alpha=0.16, zorder=1)
    axes[1].plot(iters, [r["delta_p_pa"] / 1000.0 for r in curve], "o-", color=NAVY, lw=1.9, ms=4.8, markerfacecolor="white", markeredgewidth=1.3, label=r"$\alpha_{U,h} = 0.9$ trajectory", zorder=3)

    rel_styles = [
        (NAVY, "D", 68),
        (TEAL, "s", 68),
        (VERMILION, "^", 78),
    ]
    for rel, (col, mk, sz) in zip(c5["relaxation_invariance"], rel_styles):
        axes[1].scatter(
            [rel["converged_iter"]],
            [rel["delta_p_pa"] / 1000.0],
            color=col,
            marker=mk,
            s=sz,
            edgecolors=CHARCOAL,
            linewidths=0.95,
            zorder=5,
            label=rf"$\alpha = {rel['alpha_relax']:g}$ ($k = {rel['converged_iter']}$, $\Delta p = {rel['delta_p_pa']/1000:.2f}$ kPa)",
        )
    axes[1].axhline(dp_vals[0], color=MID_GRAY, ls=":", lw=0.95, zorder=2)
    axes[1].set_xlim(0, 1060)
    axes[1].set_ylim(81.0, 114.5)
    axes[1].set_xlabel(r"SIMPLEC Iteration $k$")
    axes[1].set_ylabel(r"Duct Pressure Drop $\Delta p$ (kPa)")
    set_panel_title(axes[1], "(b)", "Pressure-Drop & Relaxation Invariance")
    axes[1].legend(loc="upper right", fontsize=8.3)

    fig.tight_layout(w_pad=1.8)
    return save_fig(fig, "fig10_vv_squarebend_closure.png")


if __name__ == "__main__":
    apply_cmame_rcparams()
    for old in (
        "fig_1_exp2_contract_benchmark.png",
        "fig_2_exp1_dual_track_funnel.png",
        "fig_3_exp1_evolution_and_sensitivity.png",
        "fig_4_tokens_and_conservation.png",
        "fig_4_token_economics.png",
    ):
        p_old = OUT_DIR / old
        if p_old.exists():
            p_old.unlink()

    outputs = [
        make_fig1(),
        make_fig2(),
        make_fig3(),
        make_fig4(),
        make_fig5(),
        make_fig6(),
        make_fig7(),
        make_fig8(),
        make_fig9(),
    ]
    print(f"Generated {len(outputs)} high-readability CMAME {DPI}-DPI figures:")
    for p in outputs:
        print(f"  {p.name} ({p.stat().st_size:,} bytes)")
