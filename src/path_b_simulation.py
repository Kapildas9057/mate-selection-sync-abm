"""Stage 2 (Path B): 24-Month Multi-Attachment Agent-Based Model (`src/path_b_simulation.py`).

Implements:
  - Monthly neurobiological evolution of Passion (P), Intimacy (I), and Conflict/Burnout (C)
  - Attachment-contingent volatility sensitivity, pacing penalty, and breakup thresholds
  - Experiment 1 (240,000 dyads across 30 seeds: 180k primary + 60k IR) + Month-3 Anxious Passion check
  - Experiment 2 (540,000 dyads across 30 seeds: 3 x 3 x 4 factorial crossover grid)
  - Non-parametric Mann-Whitney U, Holm-Bonferroni multiplicity correction, Cliff's delta, and 95% t-CIs
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.bridge_entry_gate import CalibratedBridgeParams, evaluate_bridge_gate
from src.config import (
    ATTACHMENT_MATRIX,
    ATTACHMENT_ORDER,
    BASELINE_GAMMA,
    CONFLICT_INTIMACY_DAMPING,
     C_INIT,
    EPS_C_SD,
    EPS_I_SD,
    EPS_P_SD,
    EXP1_ALL_REGIMES,
    EXP1_DYADS_PER_REGIME_SEED,
    EXP1_PRIMARY_REGIMES,
    EXP1_T_PRE,
    EXP2_ATTR_ORDER,
    EXP2_ATTR_TIERS,
    EXP2_DYADS_PER_CELL_SEED,
    EXP2_REGIMES,
    EXP2_T_PRE_GRID,
    HABITUATION_CLIFF_MONTH,
    HABITUATION_EARLY,
    HABITUATION_LATE,
    HORIZON_MONTHS,
    INTIMACY_PACE_PENALTY,
    INTIMACY_VOL_PENALTY,
    I_INIT,
    MC_SEEDS,
    OUTPUTS_DIR,
    PACE_EARLY_MONTH,
    PACE_MULT_EARLY,
    PACE_MULT_LATE,
    PACE_THRESHOLD,
    PASSION_NOVELTY_COEF,
    POPULATION_PRIORS,
    P_INIT_ATTR_SLOPE,
    P_INIT_BOUNDS,
    P_INIT_INTERCEPT,
    P_INIT_NOISE_SD,
    REGIME_PROFILES,
    RegimeProfile,
    UTILITY_SHIFT_MONTH,
    UTILITY_WEIGHTS_EARLY,
    UTILITY_WEIGHTS_LATE,
    VOL_MOD_EARLY,
    VOL_MOD_LATE,
)
from src.path_a_calibration import compute_cliffs_delta


def get_attachment_parameter_vectors() -> dict[str, np.ndarray]:
    """Return ordered length-4 parameter arrays matching `ATTACHMENT_ORDER`."""
    return {
        "g_resp": np.array([ATTACHMENT_MATRIX[a].g_resp for a in ATTACHMENT_ORDER], dtype=float),
        "alpha_vol": np.array(
            [ATTACHMENT_MATRIX[a].alpha_vol for a in ATTACHMENT_ORDER], dtype=float
        ),
        "delta_vol": np.array(
            [ATTACHMENT_MATRIX[a].delta_vol for a in ATTACHMENT_ORDER], dtype=float
        ),
        "kappa_pace": np.array(
            [ATTACHMENT_MATRIX[a].kappa_pace for a in ATTACHMENT_ORDER], dtype=float
        ),
        "theta_a": np.array([ATTACHMENT_MATRIX[a].theta_a for a in ATTACHMENT_ORDER], dtype=float),
    }


def get_prior_prob_vector(prior_name: str = "NCS_Baseline") -> np.ndarray:
    """Return length-4 categorical probability vector summing to 1.0."""
    prior_dict = POPULATION_PRIORS[prior_name]
    probs = np.array([prior_dict[a] for a in ATTACHMENT_ORDER], dtype=float)
    if not np.isclose(np.sum(probs), 1.0, atol=1e-9):
        raise ValueError(f"Attachment prior `{prior_name}` does not sum to 1.0: {probs}")
    return probs / np.sum(probs)


def summarize_seed_series(values: np.ndarray) -> dict[str, float]:
    """Compute mean, SD, 95% t-distribution CI, median, IQR, min, and max across seeds."""
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    if n == 0:
        return {
            "mean": 0.0,
            "sd": 0.0,
            "se": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "median": 0.0,
            "q25": 0.0,
            "q75": 0.0,
            "iqr": 0.0,
            "min": 0.0,
            "max": 0.0,
            "n": 0,
        }
    mean_val = float(np.mean(arr))
    if n >= 2:
        sd_val = float(np.std(arr, ddof=1))
        se_val = float(sd_val / np.sqrt(n))
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        hw = t_crit * se_val
    else:
        sd_val = 0.0
        se_val = 0.0
        hw = 0.0
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "mean": mean_val,
        "sd": sd_val,
        "se": se_val,
        "ci95_low": float(mean_val - hw),
        "ci95_high": float(mean_val + hw),
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "n": n,
    }


def compare_seed_outcomes(
    x: np.ndarray,
    y: np.ndarray,
    label_x: str,
    label_y: str,
) -> dict[str, Any]:
    """Two-sided Mann-Whitney U test, Cliff's delta, and difference summary."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    u_stat, p_raw = stats.mannwhitneyu(x_arr, y_arr, alternative="two-sided")
    mean_x = float(np.mean(x_arr))
    mean_y = float(np.mean(y_arr))
    diff = mean_x - mean_y
    return {
        "label_x": label_x,
        "label_y": label_y,
        "n_x": int(x_arr.size),
        "n_y": int(y_arr.size),
        "mean_x": mean_x,
        "mean_y": mean_y,
        "diff": diff,
        "diff_pct_pts": float(100.0 * diff),
        "u_stat": float(u_stat),
        "p_raw": float(p_raw),
        "cliffs_delta": compute_cliffs_delta(x_arr, y_arr),
    }


def apply_holm_correction(
    comparisons: list[dict[str, Any]],
    out_key: str = "p_holm",
) -> list[dict[str, Any]]:
    """Attach Holm-Bonferroni step-down adjusted p-values in place and return list."""
    if not comparisons:
        return comparisons
    p_raw_list = [float(c["p_raw"]) for c in comparisons]
    _, p_adj, _, _ = multipletests(p_raw_list, alpha=0.05, method="holm")
    for comp, adj_val in zip(comparisons, p_adj):
        comp[out_key] = float(adj_val)
    return comparisons


def simulate_dyad_cohort(
    bridge_params: CalibratedBridgeParams,
    regime: RegimeProfile,
    n_dyads: int,
    t_pre: float,
    z_attr_fixed: float | None,
    prior_probs: np.ndarray,
    rng: np.random.Generator,
    scale_factors: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Simulate a cohort of `n_dyads` from Month 0 Bridge Gate through Month 24."""
    sf = scale_factors or {}
    s_alpha = float(sf.get("alpha_vol", 1.0))
    s_delta = float(sf.get("delta_vol", 1.0))
    s_kappa = float(sf.get("kappa_pace", 1.0))
    s_theta = float(sf.get("theta_a", 1.0))
    s_gamma = float(sf.get("gamma", 1.0))

    if z_attr_fixed is None:
        z_attr = rng.normal(0.0, 1.0, size=n_dyads)
    else:
        z_attr = np.full(n_dyads, float(z_attr_fixed), dtype=float)

    att_idx = rng.choice(len(ATTACHMENT_ORDER), size=n_dyads, p=prior_probs)
    att_vecs = get_attachment_parameter_vectors()

    g_resp = att_vecs["g_resp"][att_idx]
    alpha_vol = (att_vecs["alpha_vol"] * s_alpha)[att_idx]
    delta_vol = (att_vecs["delta_vol"] * s_delta)[att_idx]
    kappa_pace = (att_vecs["kappa_pace"] * s_kappa)[att_idx]
    theta_a = (att_vecs["theta_a"] * s_theta)[att_idx]

    # Month-0 Calibrated Bridge Entry Gate
    entered, p_0 = evaluate_bridge_gate(
        params=bridge_params,
        z_attr=z_attr,
        regime=regime,
        t_pre=t_pre,
        rng=rng,
        gamma=BASELINE_GAMMA * s_gamma,
    )
    active = entered.copy()

    # Initialize neurobiological state variables for dyads clearing the gate
    P = np.clip(
        P_INIT_INTERCEPT
        + P_INIT_ATTR_SLOPE * z_attr
        + rng.normal(0.0, P_INIT_NOISE_SD, size=n_dyads),
        P_INIT_BOUNDS[0],
        P_INIT_BOUNDS[1],
    )
    I = np.full(n_dyads, I_INIT, dtype=float)
    C = np.full(n_dyads, C_INIT, dtype=float)

    survival_curve = np.zeros(HORIZON_MONTHS + 1, dtype=float)
    att_survival = np.zeros((len(ATTACHMENT_ORDER), HORIZON_MONTHS + 1), dtype=float)
    att_masks = [(att_idx == a_i) for a_i in range(len(ATTACHMENT_ORDER))]

    survival_curve[0] = float(np.mean(active))
    for a_i, m_a in enumerate(att_masks):
        att_survival[a_i, 0] = float(np.mean(active[m_a])) if np.any(m_a) else 0.0

    anxious_idx = ATTACHMENT_ORDER.index("Anxious")
    anxious_mask = att_masks[anxious_idx]
    anx_p3_entering_vals = np.array([], dtype=float)
    anx_p3_post_vals = np.array([], dtype=float)
    anx_p3_all_entered_vals = np.array([], dtype=float)

    pace_excess = max(0.0, regime.d_s - PACE_THRESHOLD)

    for t in range(1, HORIZON_MONTHS + 1):
        h_t = HABITUATION_EARLY if t <= HABITUATION_CLIFF_MONTH else HABITUATION_LATE
        m_t = VOL_MOD_EARLY if t <= UTILITY_SHIFT_MONTH else VOL_MOD_LATE
        pace_mult = PACE_MULT_EARLY if t <= PACE_EARLY_MONTH else PACE_MULT_LATE
        phi_pace = kappa_pace * pace_excess * pace_mult

        eps_P = rng.normal(0.0, EPS_P_SD, size=n_dyads)
        eps_I = rng.normal(0.0, EPS_I_SD, size=n_dyads)
        eps_C = rng.normal(0.0, EPS_C_SD, size=n_dyads)

        P = np.clip(
            P - h_t + PASSION_NOVELTY_COEF * regime.v_s + alpha_vol * regime.lambda_s * m_t + eps_P,
            0.0,
            1.0,
        )
        I = np.clip(
            I
            + g_resp * regime.r_s
            - INTIMACY_VOL_PENALTY * regime.lambda_s
            - INTIMACY_PACE_PENALTY * phi_pace
            + eps_I,
            0.0,
            1.0,
        )
        C = np.clip(
            C + delta_vol * regime.lambda_s + phi_pace - CONFLICT_INTIMACY_DAMPING * I + eps_C,
            0.0,
            1.0,
        )

        if t == 3:
            # Active Anxious-Preoccupied dyads experiencing Month-3 Passion prior to M3 breakup
            anx_entering_m3 = active & anxious_mask
            anx_p3_entering_vals = P[anx_entering_m3].copy()
            anx_p3_all_entered_vals = P[entered & anxious_mask].copy()

        if t <= UTILITY_SHIFT_MONTH:
            w_p, w_i, w_c = UTILITY_WEIGHTS_EARLY
        else:
            w_p, w_i, w_c = UTILITY_WEIGHTS_LATE
        U_t = w_p * P + w_i * I + w_c * C

        active = active & (U_t >= theta_a)

        if t == 3:
            anx_p3_post_vals = P[active & anxious_mask].copy()

        survival_curve[t] = float(np.mean(active))
        for a_i, m_a in enumerate(att_masks):
            att_survival[a_i, t] = float(np.mean(active[m_a])) if np.any(m_a) else 0.0

    n_entered = int(np.sum(entered))
    n_m24 = int(np.sum(active))
    cond_m24_given_entry = float(n_m24 / n_entered) if n_entered > 0 else 0.0

    return {
        "n_dyads": int(n_dyads),
        "n_entered_m0": n_entered,
        "n_survived_m24": n_m24,
        "mean_p0_prob": float(np.mean(p_0)),
        "conditional_m24_given_m0": cond_m24_given_entry,
        "survival_curve": survival_curve,
        "att_survival": att_survival,
        "anx_p3_entering_vals": anx_p3_entering_vals,
        "anx_p3_post_vals": anx_p3_post_vals,
        "anx_p3_all_entered_vals": anx_p3_all_entered_vals,
    }


def run_experiment_1(
    bridge_params: CalibratedBridgeParams,
    prior_name: str = "NCS_Baseline",
    seeds: tuple[int, ...] = MC_SEEDS,
    dyads_per_regime_seed: int = EXP1_DYADS_PER_REGIME_SEED,
) -> dict[str, Any]:
    """Run Experiment 1: 30 seeds x 4 regimes (`Hypo`, `Perfect`, `Hyper`, `IR`) at `t_pre = 0`."""
    prior_probs = get_prior_prob_vector(prior_name)
    n_seeds = len(seeds)
    n_months = HORIZON_MONTHS + 1

    seed_curves: dict[str, np.ndarray] = {
        reg: np.zeros((n_seeds, n_months), dtype=float) for reg in EXP1_ALL_REGIMES
    }
    seed_att_curves: dict[str, np.ndarray] = {
        reg: np.zeros((n_seeds, len(ATTACHMENT_ORDER), n_months), dtype=float)
        for reg in EXP1_ALL_REGIMES
    }
    seed_cond_m24: dict[str, np.ndarray] = {
        reg: np.zeros(n_seeds, dtype=float) for reg in EXP1_ALL_REGIMES
    }

    # Month-3 Anxious Passion tracking
    anx_p3_seed_means_entering: dict[str, list[float]] = {reg: [] for reg in EXP1_ALL_REGIMES}
    anx_p3_pooled_entering: dict[str, list[np.ndarray]] = {reg: [] for reg in EXP1_ALL_REGIMES}
    anx_p3_pooled_all_entered: dict[str, list[np.ndarray]] = {reg: [] for reg in EXP1_ALL_REGIMES}
    anx_p3_post_counts: dict[str, int] = {reg: 0 for reg in EXP1_ALL_REGIMES}

    primary_dyad_count = 0
    ir_dyad_count = 0

    for s_idx, seed in enumerate(seeds):
        for r_idx, reg_name in enumerate(EXP1_ALL_REGIMES):
            ss = np.random.SeedSequence([int(seed), 101, int(r_idx)])
            rng = np.random.default_rng(ss)
            cohort = simulate_dyad_cohort(
                bridge_params=bridge_params,
                regime=REGIME_PROFILES[reg_name],
                n_dyads=dyads_per_regime_seed,
                t_pre=EXP1_T_PRE,
                z_attr_fixed=None,
                prior_probs=prior_probs,
                rng=rng,
            )
            seed_curves[reg_name][s_idx, :] = cohort["survival_curve"]
            seed_att_curves[reg_name][s_idx, :, :] = cohort["att_survival"]
            seed_cond_m24[reg_name][s_idx] = cohort["conditional_m24_given_m0"]

            if reg_name in EXP1_PRIMARY_REGIMES:
                primary_dyad_count += cohort["n_dyads"]
            else:
                ir_dyad_count += cohort["n_dyads"]

            ent_vals = cohort["anx_p3_entering_vals"]
            if ent_vals.size > 0:
                anx_p3_seed_means_entering[reg_name].append(float(np.mean(ent_vals)))
                anx_p3_pooled_entering[reg_name].append(ent_vals)
            all_ent = cohort["anx_p3_all_entered_vals"]
            if all_ent.size > 0:
                anx_p3_pooled_all_entered[reg_name].append(all_ent)
            anx_p3_post_counts[reg_name] += int(cohort["anx_p3_post_vals"].size)

    regime_summaries: dict[str, Any] = {}
    for reg_name in EXP1_ALL_REGIMES:
        mat = seed_curves[reg_name]  # (30, 25)
        monthly_stats = [summarize_seed_series(mat[:, m]) for m in range(n_months)]

        att_m24_summary: dict[str, dict[str, float]] = {}
        for a_i, att_name in enumerate(ATTACHMENT_ORDER):
            att_m24_summary[att_name] = summarize_seed_series(seed_att_curves[reg_name][:, a_i, 24])

        regime_summaries[reg_name] = {
            "M0": monthly_stats[0],
            "M3": monthly_stats[3],
            "M6": monthly_stats[6],
            "M12": monthly_stats[12],
            "M24": monthly_stats[24],
            "conditional_M24_given_M0": summarize_seed_series(seed_cond_m24[reg_name]),
            "monthly_curve": monthly_stats,
            "attachment_M24": att_m24_summary,
            "seed_M24_values": [float(v) for v in mat[:, 24]],
        }

    # H2 Pairwise Mann-Whitney U tests on M24 survival across 30 seeds
    m24_perf = seed_curves["Perfect"][:, 24]
    m24_hypo = seed_curves["Hypo"][:, 24]
    m24_hyper = seed_curves["Hyper"][:, 24]
    m24_ir = seed_curves["IR"][:, 24]

    h2_primary_tests = [
        compare_seed_outcomes(m24_perf, m24_hypo, "Perfect", "Hypo"),
        compare_seed_outcomes(m24_perf, m24_hyper, "Perfect", "Hyper"),
    ]
    apply_holm_correction(h2_primary_tests, out_key="p_holm_primary")

    h2_all_tests = [
        compare_seed_outcomes(m24_perf, m24_hypo, "Perfect", "Hypo"),
        compare_seed_outcomes(m24_perf, m24_hyper, "Perfect", "Hyper"),
        compare_seed_outcomes(m24_perf, m24_ir, "Perfect", "IR"),
    ]
    apply_holm_correction(h2_all_tests, out_key="p_holm_all3")
    for idx_p, comp_p in enumerate(h2_primary_tests):
        h2_all_tests[idx_p]["p_holm_primary"] = comp_p["p_holm_primary"]

    # Month-3 Anxious-Preoccupied Passion (`P_3`) Check: IR vs Perfect
    ir_p3_pooled = (
        np.concatenate(anx_p3_pooled_entering["IR"])
        if anx_p3_pooled_entering["IR"]
        else np.array([], dtype=float)
    )
    perf_p3_pooled = (
        np.concatenate(anx_p3_pooled_entering["Perfect"])
        if anx_p3_pooled_entering["Perfect"]
        else np.array([], dtype=float)
    )
    ir_p3_seeds = np.asarray(anx_p3_seed_means_entering["IR"], dtype=float)
    perf_p3_seeds = np.asarray(anx_p3_seed_means_entering["Perfect"], dtype=float)

    if ir_p3_seeds.size >= 2 and perf_p3_seeds.size >= 2:
        p3_seed_test = compare_seed_outcomes(
            ir_p3_seeds, perf_p3_seeds, "IR_Anxious_P3", "Perfect_Anxious_P3"
        )
    else:
        p3_seed_test = compare_seed_outcomes(
            ir_p3_pooled, perf_p3_pooled, "IR_Anxious_P3", "Perfect_Anxious_P3"
        )

    p3_dyad_test = compare_seed_outcomes(
        ir_p3_pooled, perf_p3_pooled, "IR_Anxious_P3_Dyads", "Perfect_Anxious_P3_Dyads"
    )

    ir_all_ent_arr = (
        np.concatenate(anx_p3_pooled_all_entered["IR"])
        if anx_p3_pooled_all_entered["IR"]
        else np.array([], dtype=float)
    )
    perf_all_ent_arr = (
        np.concatenate(anx_p3_pooled_all_entered["Perfect"])
        if anx_p3_pooled_all_entered["Perfect"]
        else np.array([], dtype=float)
    )

    anxious_p3_check = {
        "definition": (
            "Mean Month-3 Passion (P_3) among Anxious-Preoccupied dyads active in Month 3 "
            "(survived M1-M2 into M3 prior to end-of-M3 conflict dissolution)."
        ),
        "IR_seed_summary": summarize_seed_series(ir_p3_seeds),
        "Perfect_seed_summary": summarize_seed_series(perf_p3_seeds),
        "IR_active_entering_m3_dyads": int(ir_p3_pooled.size),
        "Perfect_active_entering_m3_dyads": int(perf_p3_pooled.size),
        "IR_active_post_m3_dyads": int(anx_p3_post_counts["IR"]),
        "Perfect_active_post_m3_dyads": int(anx_p3_post_counts["Perfect"]),
        "IR_pooled_mean_P3": float(np.mean(ir_p3_pooled)) if ir_p3_pooled.size > 0 else 0.0,
        "Perfect_pooled_mean_P3": (
            float(np.mean(perf_p3_pooled)) if perf_p3_pooled.size > 0 else 0.0
        ),
        "IR_all_entered_m0_mean_P3": (
            float(np.mean(ir_all_ent_arr)) if ir_all_ent_arr.size > 0 else 0.0
        ),
        "Perfect_all_entered_m0_mean_P3": (
            float(np.mean(perf_all_ent_arr)) if perf_all_ent_arr.size > 0 else 0.0
        ),
        "seed_level_mann_whitney": p3_seed_test,
        "dyad_level_mann_whitney": p3_dyad_test,
    }

    return {
        "prior_name": prior_name,
        "n_seeds": n_seeds,
        "dyads_per_regime_seed": dyads_per_regime_seed,
        "primary_dyads_total": int(primary_dyad_count),
        "ir_dyads_total": int(ir_dyad_count),
        "total_dyads": int(primary_dyad_count + ir_dyad_count),
        "regimes": regime_summaries,
        "h2_tests": h2_all_tests,
        "anxious_m3_passion_check": anxious_p3_check,
    }


def run_experiment_2(
    bridge_params: CalibratedBridgeParams,
    prior_name: str = "NCS_Baseline",
    seeds: tuple[int, ...] = MC_SEEDS,
    dyads_per_cell_seed: int = EXP2_DYADS_PER_CELL_SEED,
    t_pre_grid: tuple[int, ...] = EXP2_T_PRE_GRID,
) -> dict[str, Any]:
    """Run Experiment 2: Full `3 x 3 x 4` factorial grid (`540,000` dyads across 30 seeds)."""
    prior_probs = get_prior_prob_vector(prior_name)
    n_seeds = len(seeds)

    cells_list = [
        (tier_name, reg_name, int(t_pre))
        for tier_name in EXP2_ATTR_ORDER
        for reg_name in EXP2_REGIMES
        for t_pre in t_pre_grid
    ]

    seed_m0: dict[tuple[str, str, int], np.ndarray] = {
        cell: np.zeros(n_seeds, dtype=float) for cell in cells_list
    }
    seed_m12: dict[tuple[str, str, int], np.ndarray] = {
        cell: np.zeros(n_seeds, dtype=float) for cell in cells_list
    }
    seed_m24: dict[tuple[str, str, int], np.ndarray] = {
        cell: np.zeros(n_seeds, dtype=float) for cell in cells_list
    }

    total_dyads = 0
    for s_idx, seed in enumerate(seeds):
        for c_idx, (tier_name, reg_name, t_pre) in enumerate(cells_list):
            ss = np.random.SeedSequence([int(seed), 202, int(c_idx)])
            rng = np.random.default_rng(ss)
            cohort = simulate_dyad_cohort(
                bridge_params=bridge_params,
                regime=REGIME_PROFILES[reg_name],
                n_dyads=dyads_per_cell_seed,
                t_pre=float(t_pre),
                z_attr_fixed=EXP2_ATTR_TIERS[tier_name],
                prior_probs=prior_probs,
                rng=rng,
            )
            curve = cohort["survival_curve"]
            seed_m0[(tier_name, reg_name, t_pre)][s_idx] = curve[0]
            seed_m12[(tier_name, reg_name, t_pre)][s_idx] = curve[12]
            seed_m24[(tier_name, reg_name, t_pre)][s_idx] = curve[24]
            total_dyads += cohort["n_dyads"]

    grid_records: list[dict[str, Any]] = []
    cell_lookup: dict[str, dict[str, Any]] = {}
    for tier_name, reg_name, t_pre in cells_list:
        key = f"{tier_name}__{reg_name}__t{t_pre}"
        m0_stats = summarize_seed_series(seed_m0[(tier_name, reg_name, t_pre)])
        m12_stats = summarize_seed_series(seed_m12[(tier_name, reg_name, t_pre)])
        m24_stats = summarize_seed_series(seed_m24[(tier_name, reg_name, t_pre)])
        rec = {
            "cell_key": key,
            "attr_tier": tier_name,
            "z_attr": EXP2_ATTR_TIERS[tier_name],
            "regime": reg_name,
            "t_pre": int(t_pre),
            "M0": m0_stats,
            "M12": m12_stats,
            "M24": m24_stats,
            "seed_M24_values": [float(v) for v in seed_m24[(tier_name, reg_name, t_pre)]],
        }
        grid_records.append(rec)
        cell_lookup[key] = rec

    # Crossover trajectory tests across t_pre
    crossover_by_tpre: list[dict[str, Any]] = []
    for t_pre in t_pre_grid:
        s_sub5_perf = seed_m24[("Sub-5", "Perfect", t_pre)]
        s_top_hypo = seed_m24[("Top-Decile", "Hypo", t_pre)]
        s_top_hyper = seed_m24[("Top-Decile", "Hyper", t_pre)]

        c_hypo = compare_seed_outcomes(
            s_sub5_perf,
            s_top_hypo,
            f"Sub-5+Perfect (t_pre={t_pre})",
            f"Top-Decile+Hypo (t_pre={t_pre})",
        )
        c_hypo["t_pre"] = int(t_pre)
        c_hypo["comparator"] = "Top-Decile + Hypo"

        c_hyper = compare_seed_outcomes(
            s_sub5_perf,
            s_top_hyper,
            f"Sub-5+Perfect (t_pre={t_pre})",
            f"Top-Decile+Hyper (t_pre={t_pre})",
        )
        c_hyper["t_pre"] = int(t_pre)
        c_hyper["comparator"] = "Top-Decile + Hyper"

        crossover_by_tpre.extend([c_hypo, c_hyper])

    apply_holm_correction(crossover_by_tpre, out_key="p_holm_grid8")

    # Focal H3 tests strictly at t_pre = 9 (2-comparison Holm family)
    h3_focal_t9 = [c for c in crossover_by_tpre if c["t_pre"] == 9]
    if h3_focal_t9:
        apply_holm_correction(h3_focal_t9, out_key="p_holm_t9")

    # Interpolated linear crossover month t_pre* (where Sub-5+Perfect overtakes comparator)
    interpolated_crossovers: dict[str, float | None] = {}
    if len(t_pre_grid) >= 2:
        t_arr = np.array(t_pre_grid, dtype=float)
        sub5_means = np.array(
            [cell_lookup[f"Sub-5__Perfect__t{t}"]["M24"]["mean"] for t in t_pre_grid]
        )
        for comp_reg in ("Hypo", "Hyper"):
            comp_means = np.array(
                [cell_lookup[f"Top-Decile__{comp_reg}__t{t}"]["M24"]["mean"] for t in t_pre_grid]
            )
            diff_arr = sub5_means - comp_means
            t_star: float | None = None
            if diff_arr[0] >= 0.0:
                t_star = float(t_arr[0])
            else:
                for idx in range(len(t_arr) - 1):
                    if diff_arr[idx] < 0.0 <= diff_arr[idx + 1]:
                        denom = diff_arr[idx + 1] - diff_arr[idx]
                        frac = (-diff_arr[idx] / denom) if denom != 0.0 else 0.0
                        t_star = float(t_arr[idx] + frac * (t_arr[idx + 1] - t_arr[idx]))
                        break
            interpolated_crossovers[f"vs_TopDecile_{comp_reg}"] = t_star

    return {
        "prior_name": prior_name,
        "n_seeds": n_seeds,
        "n_cells": len(cells_list),
        "dyads_per_cell_seed": dyads_per_cell_seed,
        "total_dyads": int(total_dyads),
        "cells": grid_records,
        "cell_lookup": cell_lookup,
        "crossover_tests_all_tpre": crossover_by_tpre,
        "h3_focal_t9_tests": h3_focal_t9,
        "interpolated_crossover_months": interpolated_crossovers,
    }


def run_path_b_simulations(
    bridge_params: CalibratedBridgeParams,
    outputs_dir: Path = OUTPUTS_DIR,
) -> dict[str, Any]:
    """Execute Stage 2 Experiments 1 and 2 on NCS Baseline and export CSV/JSON summaries."""
    outputs_dir.mkdir(parents=True, exist_ok=True)

    exp1_res = run_experiment_1(bridge_params=bridge_params, prior_name="NCS_Baseline")
    exp2_res = run_experiment_2(bridge_params=bridge_params, prior_name="NCS_Baseline")

    # Export flat CSV tables for reproducibility
    exp1_rows = []
    for reg_name in EXP1_ALL_REGIMES:
        r_obj = exp1_res["regimes"][reg_name]
        for month_idx, m_stat in enumerate(r_obj["monthly_curve"]):
            exp1_rows.append(
                {
                    "regime": reg_name,
                    "month": month_idx,
                    "mean_survival": m_stat["mean"],
                    "sd_survival": m_stat["sd"],
                    "ci95_low": m_stat["ci95_low"],
                    "ci95_high": m_stat["ci95_high"],
                }
            )
    pd.DataFrame(exp1_rows).to_csv(outputs_dir / "stage2_exp1_monthly_curves.csv", index=False)

    exp2_rows = []
    for rec in exp2_res["cells"]:
        exp2_rows.append(
            {
                "attr_tier": rec["attr_tier"],
                "z_attr": rec["z_attr"],
                "regime": rec["regime"],
                "t_pre": rec["t_pre"],
                "M0_mean": rec["M0"]["mean"],
                "M12_mean": rec["M12"]["mean"],
                "M24_mean": rec["M24"]["mean"],
                "M24_sd": rec["M24"]["sd"],
                "M24_ci95_low": rec["M24"]["ci95_low"],
                "M24_ci95_high": rec["M24"]["ci95_high"],
            }
        )
    pd.DataFrame(exp2_rows).to_csv(outputs_dir / "stage2_exp2_factorial_grid.csv", index=False)

    payload = {
        "exp1": exp1_res,
        "exp2": exp2_res,
    }
    with (outputs_dir / "stage2_results.json").open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)

    return payload
