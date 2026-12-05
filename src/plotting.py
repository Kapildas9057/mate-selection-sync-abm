"""Six Publication-Ready 300-DPI Figures (`src/plotting.py`).

Generates:
  1. `outputs/fig1_empirical_betas.png`
  2. `outputs/fig1b_empirical_archetypes.png`
  3. `outputs/fig2_24month_survival.png`
  4. `outputs/fig3_attachment_heatmap.png`
  5. `outputs/fig4_sub5_crossover.png`
  6. `outputs/fig5_lhs_robustness.png`
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import (
    ATTACHMENT_ORDER,
    EXP1_ALL_REGIMES,
    EXP2_T_PRE_GRID,
    MODEL1_PREDICTORS,
    OUTPUTS_DIR,
)

# Colorblind-safe Okabe-Ito inspired scientific palette
PALETTE = {
    "Perfect": "#0072B2",
    "Hypo": "#7F7F7F",
    "Hyper": "#D55E00",
    "IR": "#CC79A7",
    "Positive": "#0072B2",
    "Negative": "#D55E00",
    "Null": "#666666",
}

PREDICTOR_LABELS = {
    "z_attr_o": "Physical Attractiveness (z_attr_o)",
    "z_fun_o": "Conversational Fun / Play (z_fun_o)",
    "z_shar_o": "Shared Interests / Sync (z_shar_o)",
    "z_sinc_o": "Perceived Sincerity (z_sinc_o)",
    "z_intel_o": "Perceived Intelligence (z_intel_o)",
    "z_amb_o": "Perceived Ambition (z_amb_o)",
    "z_prob_o": "Expected Reciprocity (z_prob_o)",
    "z_LOO": "Initiator Unselectivity (z_LOO)",
    "z_LOO_sq": "Quadratic Unselectivity (z_LOO²)",
    "gender": "Male Initiator Indicator (gender=1)",
}


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 11.0,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "figure.dpi": 300,
            "savefig.dpi": 300,
        }
    )


def plot_fig1_empirical_betas(
    stage1_data: dict[str, Any],
    outputs_dir: Path = OUTPUTS_DIR,
) -> Path:
    """Figure 1: Model 1 Forest Plot of standardized betas with 95% participant-clustered CIs."""
    _configure_style()
    m1 = stage1_data["model1_primary"]
    coefs = m1["coefficients"]

    terms = list(reversed(MODEL1_PREDICTORS))
    betas = np.array([coefs[t]["beta"] for t in terms])
    ci_lows = np.array([coefs[t]["ci_low"] for t in terms])
    ci_highs = np.array([coefs[t]["ci_high"] for t in terms])
    pvals = np.array([coefs[t]["p_value"] for t in terms])
    ors = np.array([coefs[t]["odds_ratio"] for t in terms])

    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    y_pos = np.arange(len(terms))

    ax.axvline(0.0, color="#222222", linestyle="--", linewidth=1.2, zorder=1)

    for idx, (b, lo, hi, pv, or_v) in enumerate(zip(betas, ci_lows, ci_highs, pvals, ors)):
        if pv < 0.05 and b > 0:
            col = PALETTE["Positive"]
        elif pv < 0.05 and b < 0:
            col = PALETTE["Negative"]
        else:
            col = PALETTE["Null"]

        ax.errorbar(
            b,
            y_pos[idx],
            xerr=[[b - lo], [hi - b]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=2.1,
            capsize=4,
            markersize=7,
            zorder=3,
        )
        p_txt = "p < 0.001" if pv < 0.001 else f"p = {pv:.3f}"
        offset = 0.05 if b >= 0 else -0.05
        align = "left" if b >= 0 else "right"
        label_x = hi + offset if b >= 0 else lo + offset
        ax.text(
            label_x,
            y_pos[idx],
            f"β={b:+.2f} (OR={or_v:.2f}, {p_txt})",
            va="center",
            ha=align,
            fontsize=8.5,
            color="#222222",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([PREDICTOR_LABELS.get(t, t) for t in terms])
    x_span = max(abs(np.min(ci_lows)), abs(np.max(ci_highs)))
    ax.set_xlim(min(ci_lows) - 0.85, max(ci_highs) + 0.95 + 0.1 * x_span)
    ax.set_xlabel("Log-Odds Slope β (95% Participant-Clustered Liang–Zeger CI)")
    ax.set_title(
        "Stage 1 (Path A): Empirical Predictors of Partner Acceptance (dec_o)\n"
        f"Columbia Speed Dating (N = {m1['n_clean']:,} dyads, {m1['n_participants']} clusters, "
        f"McFadden Pseudo-R² = {m1['mcfadden_pseudo_r2']:.3f})"
    )
    sns.despine(top=True, right=True)
    fig.tight_layout()

    out_path = outputs_dir / "fig1_empirical_betas.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig1b_empirical_archetypes(
    stage1_data: dict[str, Any],
    outputs_dir: Path = OUTPUTS_DIR,
) -> Path:
    """Figure 1b: Real Columbia male acceptance rates (`dec_o %`, 95% CIs, `n`) across Archetypes 1–4."""
    _configure_style()
    arch_meta = stage1_data["male_archetype_discovery"]
    archs = arch_meta["archetypes"]
    mwu = arch_meta["mann_whitney_tests"]

    focal_keys = [
        "Arch1_HighLooks_OptSync",
        "Arch2_HighLooks_HypoSync",
        "Arch3_Sub5_OptSync",
        "Arch4_Sub5_HyperSync",
    ]
    short_names = [
        "Arch 1:\nHigh-Looks +\nOpt-Sync",
        "Arch 2:\nHigh-Looks +\nHypo-Sync",
        "Arch 3:\nSub-5 +\nOpt-Sync",
        "Arch 4:\nSub-5 +\nHyper-Sync",
    ]
    bar_colors = ["#0072B2", "#7F7F7F", "#009E73", "#D55E00"]

    means_pct = [100.0 * archs[k]["mean_acceptance_rate"] for k in focal_keys]
    lows_pct = [100.0 * archs[k]["ci95_low"] for k in focal_keys]
    highs_pct = [100.0 * archs[k]["ci95_high"] for k in focal_keys]
    ns = [archs[k]["n"] for k in focal_keys]

    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    x = np.arange(len(focal_keys))
    yerr_low = [m - lo for m, lo in zip(means_pct, lows_pct)]
    yerr_high = [hi - m for m, hi in zip(means_pct, highs_pct)]

    bars = ax.bar(
        x,
        means_pct,
        yerr=[yerr_low, yerr_high],
        capsize=6,
        width=0.58,
        color=bar_colors,
        edgecolor="#222222",
        linewidth=1.0,
        alpha=0.90,
        error_kw={"elinewidth": 1.8, "ecolor": "#111111"},
    )

    for idx, bar in enumerate(bars):
        top_y = highs_pct[idx] + 1.8
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            top_y,
            f"{means_pct[idx]:.1f}%\n(n = {ns[idx]})",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
        )

    # Bracket annotations for Arch 3 vs Arch 2 and Arch 3 vs Arch 4
    y_max = max(highs_pct) + 12.0
    p_3v2 = mwu["Arch3_vs_Arch2"]["p_two_sided"]
    p_3v4 = mwu["Arch3_vs_Arch4"]["p_two_sided"]

    def _fmt_p(p: float) -> str:
        return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"

    b1_y = y_max
    ax.plot([1, 1, 2, 2], [b1_y - 1.5, b1_y, b1_y, b1_y - 1.5], color="#222222", lw=1.2)
    ax.text(1.5, b1_y + 0.6, f"MWU {_fmt_p(p_3v2)}", ha="center", va="bottom", fontsize=9.0)

    b2_y = y_max + 7.0
    ax.plot([2, 2, 3, 3], [b2_y - 1.5, b2_y, b2_y, b2_y - 1.5], color="#222222", lw=1.2)
    ax.text(2.5, b2_y + 0.6, f"MWU {_fmt_p(p_3v4)}", ha="center", va="bottom", fontsize=9.0)

    other_n = archs["Other_Unclassified"]["n"]
    other_acc = 100.0 * archs["Other_Unclassified"]["mean_acceptance_rate"]
    ax.set_xticks(x)
    ax.set_xticklabels(short_names)
    ax.set_ylim(0, b2_y + 9.0)
    ax.set_ylabel("Empirical Partner Acceptance Rate dec_o (%)")
    ax.set_title(
        "Stage 1 Real Male Archetype Discovery (4-Minute Cold Speed Dating, t_pre = 0)\n"
        f"Total Male Initiators = {arch_meta['n_total_male_initiators']} "
        f"(Other/Unclassified: n = {other_n}, mean dec_o = {other_acc:.1f}%)"
    )
    sns.despine(top=True, right=True)
    fig.tight_layout()

    out_path = outputs_dir / "fig1b_empirical_archetypes.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig2_24month_survival(
    stage2_data: dict[str, Any],
    outputs_dir: Path = OUTPUTS_DIR,
) -> Path:
    """Figure 2: Exp 1 24-month survival curves with 95% CI bands & Month-12 cliff annotation."""
    _configure_style()
    exp1 = stage2_data["exp1"]
    months = np.arange(0, 25)

    fig, ax = plt.subplots(figsize=(9.5, 5.6))

    regime_labels = {
        "Perfect": "Perfect Sync (Optimal Calibration)",
        "Hypo": "Hypo-Sync (Over-Selective / Aloof)",
        "Hyper": "Hyper-Sync (Unselective / Over-Paced)",
        "IR": "Intermittent Reinforcement (IR Comparator)",
    }
    linestyles = {"Perfect": "-", "Hypo": "--", "Hyper": "-.", "IR": ":"}

    for reg in ("Perfect", "Hypo", "Hyper", "IR"):
        curve = exp1["regimes"][reg]["monthly_curve"]
        means = np.array([100.0 * c["mean"] for c in curve])
        lows = np.array([100.0 * max(0.0, c["ci95_low"]) for c in curve])
        highs = np.array([100.0 * min(1.0, c["ci95_high"]) for c in curve])

        ax.plot(
            months,
            means,
            label=f"{regime_labels[reg]} (M24 = {means[-1]:.2f}%)",
            color=PALETTE[reg],
            linestyle=linestyles[reg],
            linewidth=2.4,
        )
        ax.fill_between(months, lows, highs, color=PALETTE[reg], alpha=0.18)

    # Utility shift (M6) and Habituation cliff (M12)
    ax.axvline(6, color="#555555", linestyle=":", linewidth=1.1)
    ax.text(
        6.2,
        ax.get_ylim()[1] * 0.88,
        "Month 6:\nPassion → Intimacy\nUtility Transition",
        fontsize=8.6,
        color="#444444",
        va="top",
    )

    ax.axvline(12, color="#B22222", linestyle="--", linewidth=1.3)
    ax.annotate(
        "Month-12 Habituation Cliff\n(h_t: 0.045 → 0.070)",
        xy=(12, 100.0 * exp1["regimes"]["Perfect"]["M12"]["mean"]),
        xytext=(14.0, max(18.0, 100.0 * exp1["regimes"]["Perfect"]["M12"]["mean"] + 10.0)),
        arrowprops={"arrowstyle": "->", "color": "#B22222", "lw": 1.3},
        fontsize=9.0,
        fontweight="bold",
        color="#8B0000",
    )

    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel("Relationship Horizon (Months from Calibrated Month-0 Entry Gate)")
    ax.set_ylabel("Unconditional Cohort Survival Rate (%)")
    ax.set_title(
        "Stage 2 (Exp 1): 24-Month Dyadic Survival Across Synchronization Regimes\n"
        f"(240,000 Dyads Across 30 Monte Carlo Seeds, 95% t-Distribution CI Bands)"
    )
    ax.legend(loc="upper right", frameon=True)
    sns.despine(top=True, right=True)
    fig.tight_layout()

    out_path = outputs_dir / "fig2_24month_survival.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig3_attachment_heatmap(
    stage2_data: dict[str, Any],
    outputs_dir: Path = OUTPUTS_DIR,
) -> Path:
    """Figure 3: Month-24 survival (%) heatmap across `Regime x Attachment Style`."""
    _configure_style()
    exp1 = stage2_data["exp1"]
    regimes_ordered = ["Perfect", "Hypo", "Hyper", "IR"]

    mat_mean = np.zeros((len(regimes_ordered), len(ATTACHMENT_ORDER)), dtype=float)
    annot_mat = np.empty((len(regimes_ordered), len(ATTACHMENT_ORDER)), dtype=object)

    for r_i, reg in enumerate(regimes_ordered):
        for a_i, att in enumerate(ATTACHMENT_ORDER):
            cell = exp1["regimes"][reg]["attachment_M24"][att]
            m_pct = 100.0 * cell["mean"]
            hw_pct = 100.0 * (cell["ci95_high"] - cell["mean"])
            mat_mean[r_i, a_i] = m_pct
            annot_mat[r_i, a_i] = f"{m_pct:.2f}%\n(±{hw_pct:.2f}%)"

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    sns.heatmap(
        mat_mean,
        annot=annot_mat,
        fmt="",
        cmap="YlGnBu",
        cbar_kws={"label": "Month-24 Unconditional Survival (%)"},
        xticklabels=list(ATTACHMENT_ORDER),
        yticklabels=["Perfect Sync", "Hypo-Sync", "Hyper-Sync", "Intermittent (IR)"],
        linewidths=1.0,
        linecolor="white",
        ax=ax,
    )
    ax.set_xlabel("Adult Attachment Style (NCS Baseline Priors)")
    ax.set_ylabel("Behavioral Synchronization Regime")
    ax.set_title(
        "Stage 2 (Exp 1): Month-24 Survival (%) by Synchronization Regime × Attachment Style\n"
        "(Cell Values Show 30-Seed Mean ± 95% CI Half-Width)"
    )
    fig.tight_layout()

    out_path = outputs_dir / "fig3_attachment_heatmap.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig4_sub5_crossover(
    stage2_data: dict[str, Any],
    outputs_dir: Path = OUTPUTS_DIR,
) -> Path:
    """Figure 4: Two-panel Exp 2 acquaintance crossover (Panel A: Month-0 Entry, Panel B: Month-24 Survival)."""
    _configure_style()
    exp2 = stage2_data["exp2"]
    lookup = exp2["cell_lookup"]
    t_grid = list(EXP2_T_PRE_GRID)

    series_specs = [
        ("Sub-5", "Perfect", "Sub-5 (z = -1.0) + Perfect Sync", PALETTE["Perfect"], "o", "-"),
        ("Top-Decile", "Hypo", "Top-Decile (z = +1.3) + Hypo-Sync", PALETTE["Hypo"], "s", "--"),
        ("Top-Decile", "Hyper", "Top-Decile (z = +1.3) + Hyper-Sync", PALETTE["Hyper"], "^", "-."),
    ]

    fig, (ax_m0, ax_m24) = plt.subplots(1, 2, figsize=(13.2, 5.6))

    # Panel A: Month-0 Calibrated Entry Gate Crossover
    for tier, reg, label, color, marker, ls in series_specs:
        m0_means = np.array([100.0 * lookup[f"{tier}__{reg}__t{t}"]["M0"]["mean"] for t in t_grid])
        m0_lows = np.array(
            [100.0 * max(0.0, lookup[f"{tier}__{reg}__t{t}"]["M0"]["ci95_low"]) for t in t_grid]
        )
        m0_highs = np.array(
            [100.0 * min(1.0, lookup[f"{tier}__{reg}__t{t}"]["M0"]["ci95_high"]) for t in t_grid]
        )
        ax_m0.plot(
            t_grid,
            m0_means,
            label=label,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.3,
            markersize=7.0,
        )
        ax_m0.fill_between(t_grid, m0_lows, m0_highs, color=color, alpha=0.15)
        for tx, my in zip(t_grid, m0_means):
            ax_m0.annotate(
                f"{my:.1f}%",
                (tx, my),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8.2,
                color=color,
                fontweight="bold",
            )

    # Compute exact M0 crossover between Sub-5+Perfect and Top-Decile+Hypo
    sub5_m0 = np.array([lookup[f"Sub-5__Perfect__t{t}"]["M0"]["mean"] for t in t_grid])
    top_hypo_m0 = np.array([lookup[f"Top-Decile__Hypo__t{t}"]["M0"]["mean"] for t in t_grid])
    diff_m0 = sub5_m0 - top_hypo_m0
    for idx in range(len(t_grid) - 1):
        if diff_m0[idx] < 0.0 <= diff_m0[idx + 1]:
            frac = -diff_m0[idx] / (diff_m0[idx + 1] - diff_m0[idx])
            t_m0_star = t_grid[idx] + frac * (t_grid[idx + 1] - t_grid[idx])
            y_m0_star = 100.0 * (sub5_m0[idx] + frac * (sub5_m0[idx + 1] - sub5_m0[idx]))
            ax_m0.axvline(t_m0_star, color="#009E73", linestyle=":", linewidth=1.6)
            ax_m0.scatter([t_m0_star], [y_m0_star], color="#009E73", s=65, zorder=5)
            ax_m0.annotate(
                f"Entry Gate Crossover\nt* ≈ {t_m0_star:.2f} mo ({y_m0_star:.1f}%)",
                xy=(t_m0_star, y_m0_star),
                xytext=(t_m0_star - 0.3, y_m0_star - 18.0),
                arrowprops={"arrowstyle": "->", "color": "#006B4E", "lw": 1.2},
                ha="center",
                fontsize=8.5,
                fontweight="bold",
                color="#006B4E",
            )
            break

    ax_m0.set_xticks(t_grid)
    ax_m0.set_xticklabels([f"{t} mo" for t in t_grid])
    ax_m0.set_ylim(10, 86)
    ax_m0.set_xlabel("Pre-Dating Acquaintance Duration t_pre (Months)")
    ax_m0.set_ylabel("Month-0 Initial Relationship Entry (%)")
    ax_m0.set_title("A. Month-0 Entry Gate (γ = 0.22 Looks Decay)")
    ax_m0.legend(loc="upper right", fontsize=8.4, frameon=True)
    sns.despine(ax=ax_m0, top=True, right=True)

    # Panel B: Month-24 Unconditional Survival Dominance
    for tier, reg, label, color, marker, ls in series_specs:
        means = np.array([100.0 * lookup[f"{tier}__{reg}__t{t}"]["M24"]["mean"] for t in t_grid])
        lows = np.array(
            [100.0 * max(0.0, lookup[f"{tier}__{reg}__t{t}"]["M24"]["ci95_low"]) for t in t_grid]
        )
        highs = np.array(
            [100.0 * min(1.0, lookup[f"{tier}__{reg}__t{t}"]["M24"]["ci95_high"]) for t in t_grid]
        )
        ax_m24.plot(
            t_grid,
            means,
            label=label,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=2.3,
            markersize=7.0,
        )
        ax_m24.fill_between(t_grid, lows, highs, color=color, alpha=0.16)
        for tx, my in zip(t_grid, means):
            ax_m24.annotate(
                f"{my:.2f}%",
                (tx, my),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8.3,
                color=color,
                fontweight="bold",
            )

    ax_m24.set_xticks(t_grid)
    ax_m24.set_xticklabels([f"{t} mo" for t in t_grid])
    ax_m24.set_ylim(-0.2, 3.4)
    ax_m24.set_xlabel("Pre-Dating Acquaintance Duration t_pre (Months)")
    ax_m24.set_ylabel("Month-24 Unconditional Survival Rate (%)")
    ax_m24.set_title("B. Month-24 Survival (H3 Focal Horizon: t_pre = 9 mo)")
    t9_tests = exp2.get("h3_focal_t9_tests", [])
    if len(t9_tests) >= 2:
        d_pp = t9_tests[0]["diff_pct_pts"]
        p_h = t9_tests[0].get("p_holm_t9", t9_tests[0]["p_raw"])
        cd = t9_tests[0]["cliffs_delta"]
        p_s = f"{p_h:.2e}" if p_h < 1e-4 else f"{p_h:.4f}"
        box_txt = (
            f"At t_pre = 9 mo:\nΔ = {d_pp:+.2f} pp vs. Top-Decile Hypo & Hyper\n"
            f"Holm p = {p_s} | Cliff's δ = {cd:+.3f}"
        )
    else:
        box_txt = "H3 Focal Horizon: t_pre = 9 mo"

    ax_m24.text(
        0.04,
        0.88,
        box_txt,
        transform=ax_m24.transAxes,
        ha="left",
        va="top",
        fontsize=8.6,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.92},
    )
    sns.despine(ax=ax_m24, top=True, right=True)

    fig.suptitle(
        "Stage 2 (Exp 2): Acquaintance-Duration Gate Crossover & 24-Month Survival (540,000 Dyads)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()

    out_path = outputs_dir / "fig4_sub5_crossover.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig5_lhs_robustness(
    sensitivity_data: dict[str, Any],
    lhs_df: pd.DataFrame,
    outputs_dir: Path = OUTPUTS_DIR,
) -> Path:
    """Figure 5: Distribution of Month-24 survival advantages (`Delta_M24`) across 500 LHS draws."""
    _configure_style()
    lhs_meta = sensitivity_data["lhs_500_audit"]
    contrasts = lhs_meta["contrasts"]
    joint = lhs_meta["joint_pass_rates"]

    panels = [
        (
            "Delta_H2_Perfect_minus_Hypo",
            "H2_Perfect_minus_Hypo",
            "H2a: Perfect − Hypo (t_pre = 0)",
            "#0072B2",
        ),
        (
            "Delta_H2_Perfect_minus_Hyper",
            "H2_Perfect_minus_Hyper",
            "H2b: Perfect − Hyper (t_pre = 0)",
            "#009E73",
        ),
        (
            "Delta_H3_Sub5Perf_minus_TopHypo",
            "H3_Sub5Perf_minus_TopHypo_t9",
            "H3a: Sub-5+Perfect − Top-Decile+Hypo (t_pre = 9)",
            "#56B4E9",
        ),
        (
            "Delta_H3_Sub5Perf_minus_TopHyper",
            "H3_Sub5Perf_minus_TopHyper_t9",
            "H3b: Sub-5+Perfect − Top-Decile+Hyper (t_pre = 9)",
            "#E69F00",
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), sharey=False)
    axes_flat = axes.flatten()

    for ax, (df_col, meta_key, title_str, col) in zip(axes_flat, panels):
        vals_pct = 100.0 * lhs_df[df_col].to_numpy(dtype=float)
        c_stat = contrasts[meta_key]
        pct_pos = c_stat["pct_positive"]
        med_pct = 100.0 * c_stat["median"]
        iqr_pct = 100.0 * c_stat["iqr"]

        sns.histplot(vals_pct, bins=28, kde=True, color=col, alpha=0.65, ax=ax)
        ax.axvline(0.0, color="#C00000", linestyle="--", linewidth=1.6, label="Zero Advantage (Δ=0)")
        ax.axvline(med_pct, color="#111111", linestyle="-", linewidth=1.4, label=f"Median={med_pct:+.2f} pp")

        status_str = "PASS" if pct_pos >= 90.0 else "BELOW 90%"
        ax.set_title(title_str, fontsize=10.8, fontweight="bold")
        ax.set_xlabel("Δ Month-24 Survival (Percentage Points)")
        ax.set_ylabel("LHS Draw Count (out of 500)")
        ax.text(
            0.97,
            0.93,
            f"Pass Rate (Δ > 0): {pct_pos:.1f}% [{status_str}]\n"
            f"Median: {med_pct:+.2f} pp (IQR: {iqr_pct:.2f} pp)",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.6,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.92},
        )
        sns.despine(ax=ax, top=True, right=True)

    fig.suptitle(
        "Anti-Circularity Sensitivity Audit: 500-Draw ±30% 5D Latin Hypercube Perturbation\n"
        f"Joint H2 Pass Rate = {joint['H2_joint_pass_pct']:.1f}% | "
        f"Joint H3 Pass Rate = {joint['H3_joint_pass_pct']:.1f}% (Pre-Registered Threshold ≥ 90.0%)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()

    out_path = outputs_dir / "fig5_lhs_robustness.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_figures(
    stage1_data: dict[str, Any],
    stage2_data: dict[str, Any],
    sensitivity_data: dict[str, Any],
    lhs_df: pd.DataFrame,
    outputs_dir: Path = OUTPUTS_DIR,
) -> list[Path]:
    """Render all 6 publication-ready 300-DPI PNG figures."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_fig1_empirical_betas(stage1_data, outputs_dir),
        plot_fig1b_empirical_archetypes(stage1_data, outputs_dir),
        plot_fig2_24month_survival(stage2_data, outputs_dir),
        plot_fig3_attachment_heatmap(stage2_data, outputs_dir),
        plot_fig4_sub5_crossover(stage2_data, outputs_dir),
        plot_fig5_lhs_robustness(sensitivity_data, lhs_df, outputs_dir),
    ]
