"""Anti-Circularity Sensitivity Suite (`src/sensitivity_lhs.py`).

Implements:
  1. Cultural & Demographic Attachment Prior Sweeps (`Young_Cohort_15_24`, `Higher_Preoccupied_Cultural`)
  2. 500-Draw ±30% Latin Hypercube Sampling (`scipy.stats.qmc.LatinHypercube`) simultaneously
     perturbing (`alpha_vol`, `delta_vol`, `kappa_pace`, `theta_a`, `gamma`) in `[0.70, 1.30]`
     with `1,000` dyads/cell/draw against the pre-registered `>= 90%` robustness threshold.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.bridge_entry_gate import CalibratedBridgeParams, compute_bridge_entry_probability
from src.config import (
    ATTACHMENT_ORDER,
    BASELINE_GAMMA,
    CONFLICT_INTIMACY_DAMPING,
    C_INIT,
    EPS_C_SD,
    EPS_I_SD,
    EPS_P_SD,
    EXP2_ATTR_TIERS,
    HABITUATION_CLIFF_MONTH,
    HABITUATION_EARLY,
    HABITUATION_LATE,
    HORIZON_MONTHS,
    INTIMACY_PACE_PENALTY,
    INTIMACY_VOL_PENALTY,
    I_INIT,
    LHS_DYADS_PER_CELL_DRAW,
    LHS_NUM_DRAWS,
    LHS_PARAM_NAMES,
    LHS_PASS_THRESHOLD_PCT,
    LHS_QMC_SEED,
    LHS_SCALE_BOUNDS,
    LHS_SIM_SEED,
    OUTPUTS_DIR,
    PACE_EARLY_MONTH,
    PACE_MULT_EARLY,
    PACE_MULT_LATE,
    PACE_THRESHOLD,
    PASSION_NOVELTY_COEF,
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
from src.path_b_simulation import (
    get_attachment_parameter_vectors,
    get_prior_prob_vector,
    run_experiment_1,
    run_experiment_2,
)


def generate_lhs_scale_matrix(
    n_draws: int = LHS_NUM_DRAWS,
    bounds: tuple[float, float] = LHS_SCALE_BOUNDS,
    seed: int = LHS_QMC_SEED,
) -> np.ndarray:
    """Generate `(n_draws, 5)` Latin Hypercube scale matrix strictly in `[bounds[0], bounds[1]]`."""
    sampler = stats.qmc.LatinHypercube(d=len(LHS_PARAM_NAMES), seed=seed)
    unit_hypercube = sampler.random(n=n_draws)
    low, high = bounds
    scaled = stats.qmc.scale(
        unit_hypercube,
        l_bounds=[low] * len(LHS_PARAM_NAMES),
        u_bounds=[high] * len(LHS_PARAM_NAMES),
    )
    return np.asarray(scaled, dtype=float)


def _simulate_batched_lhs_cell(
    bridge_params: CalibratedBridgeParams,
    regime: RegimeProfile,
    scales: np.ndarray,
    n_dyads_per_draw: int,
    t_pre: float,
    z_attr_fixed: float | None,
    prior_probs: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorized `(n_draws, n_dyads_per_draw)` simulation returning Month-24 survival per draw."""
    n_draws = scales.shape[0]
    shape = (n_draws, n_dyads_per_draw)

    s_alpha = scales[:, 0:1]
    s_delta = scales[:, 1:2]
    s_kappa = scales[:, 2:3]
    s_theta = scales[:, 3:4]
    s_gamma = scales[:, 4:5]

    if z_attr_fixed is None:
        z_attr = rng.normal(0.0, 1.0, size=shape)
    else:
        z_attr = np.full(shape, float(z_attr_fixed), dtype=float)

    att_idx = rng.choice(len(ATTACHMENT_ORDER), size=shape, p=prior_probs)
    att_vecs = get_attachment_parameter_vectors()

    g_resp = att_vecs["g_resp"][att_idx]
    alpha_vol = att_vecs["alpha_vol"][att_idx] * s_alpha
    delta_vol = att_vecs["delta_vol"][att_idx] * s_delta
    kappa_pace = att_vecs["kappa_pace"][att_idx] * s_kappa
    theta_a = att_vecs["theta_a"][att_idx] * s_theta

    eps_rel = rng.normal(0.0, 1.0, size=shape)
    p_0 = compute_bridge_entry_probability(
        params=bridge_params,
        z_attr=z_attr,
        regime=regime,
        t_pre=t_pre,
        eps_rel=eps_rel,
        gamma=BASELINE_GAMMA * s_gamma,
    )
    u = rng.uniform(0.0, 1.0, size=shape)
    active = u < p_0

    P = np.clip(
        P_INIT_INTERCEPT
        + P_INIT_ATTR_SLOPE * z_attr
        + rng.normal(0.0, P_INIT_NOISE_SD, size=shape),
        P_INIT_BOUNDS[0],
        P_INIT_BOUNDS[1],
    )
    I = np.full(shape, I_INIT, dtype=float)
    C = np.full(shape, C_INIT, dtype=float)

    pace_excess = max(0.0, regime.d_s - PACE_THRESHOLD)

    for t in range(1, HORIZON_MONTHS + 1):
        h_t = HABITUATION_EARLY if t <= HABITUATION_CLIFF_MONTH else HABITUATION_LATE
        m_t = VOL_MOD_EARLY if t <= UTILITY_SHIFT_MONTH else VOL_MOD_LATE
        pace_mult = PACE_MULT_EARLY if t <= PACE_EARLY_MONTH else PACE_MULT_LATE
        phi_pace = kappa_pace * pace_excess * pace_mult

        eps_P = rng.normal(0.0, EPS_P_SD, size=shape)
        eps_I = rng.normal(0.0, EPS_I_SD, size=shape)
        eps_C = rng.normal(0.0, EPS_C_SD, size=shape)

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

        if t <= UTILITY_SHIFT_MONTH:
            w_p, w_i, w_c = UTILITY_WEIGHTS_EARLY
        else:
            w_p, w_i, w_c = UTILITY_WEIGHTS_LATE
        U_t = w_p * P + w_i * I + w_c * C
        active = active & (U_t >= theta_a)

    return np.mean(active, axis=1)


def _summarize_delta_vector(delta: np.ndarray) -> dict[str, Any]:
    """Compute median, IQR, min, max, mean, SD, and %>0 pass rate across LHS draws."""
    q25, med, q75 = np.percentile(delta, [25.0, 50.0, 75.0])
    pct_pos = float(100.0 * np.mean(delta > 0.0))
    return {
        "mean": float(np.mean(delta)),
        "sd": float(np.std(delta, ddof=1)),
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "min": float(np.min(delta)),
        "max": float(np.max(delta)),
        "pct_positive": pct_pos,
        "passes_90pct_threshold": bool(pct_pos >= LHS_PASS_THRESHOLD_PCT),
    }


def run_population_prior_sweeps(
    bridge_params: CalibratedBridgeParams,
) -> dict[str, Any]:
    """Repeat Exp 1 and Exp 2 (`t_pre = 9` crossover) under demographic/cultural attachment priors."""
    sweeps: dict[str, Any] = {}
    for prior_name in ("Young_Cohort_15_24", "Higher_Preoccupied_Cultural"):
        exp1_s = run_experiment_1(bridge_params=bridge_params, prior_name=prior_name)
        exp2_s = run_experiment_2(
            bridge_params=bridge_params,
            prior_name=prior_name,
            t_pre_grid=(9,),
        )
        sweeps[prior_name] = {
            "prior_weights": {a: float(v) for a, v in zip(ATTACHMENT_ORDER, get_prior_prob_vector(prior_name))},
            "exp1_M24": {
                reg: exp1_s["regimes"][reg]["M24"]
                for reg in ("Hypo", "Perfect", "Hyper", "IR")
            },
            "exp1_h2_tests": exp1_s["h2_tests"],
            "exp2_t9_cells": {
                "Sub-5_Perfect": exp2_s["cell_lookup"]["Sub-5__Perfect__t9"]["M24"],
                "Top-Decile_Hypo": exp2_s["cell_lookup"]["Top-Decile__Hypo__t9"]["M24"],
                "Top-Decile_Hyper": exp2_s["cell_lookup"]["Top-Decile__Hyper__t9"]["M24"],
            },
            "exp2_h3_t9_tests": exp2_s["h3_focal_t9_tests"],
        }
    return sweeps


def run_lhs_robustness_audit(
    bridge_params: CalibratedBridgeParams,
    n_draws: int = LHS_NUM_DRAWS,
    dyads_per_cell_draw: int = LHS_DYADS_PER_CELL_DRAW,
    outputs_dir: Path = OUTPUTS_DIR,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Execute 500-draw ±30% 5D Latin Hypercube sensitivity audit."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    scales = generate_lhs_scale_matrix(n_draws=n_draws)
    prior_probs = get_prior_prob_vector("NCS_Baseline")

    # 6 required evaluation cells per draw
    cell_specs: list[tuple[str, str, float, float | None]] = [
        ("H2_Perfect", "Perfect", 0.0, None),
        ("H2_Hypo", "Hypo", 0.0, None),
        ("H2_Hyper", "Hyper", 0.0, None),
        ("H3_Sub5_Perfect_t9", "Perfect", 9.0, EXP2_ATTR_TIERS["Sub-5"]),
        ("H3_TopDecile_Hypo_t9", "Hypo", 9.0, EXP2_ATTR_TIERS["Top-Decile"]),
        ("H3_TopDecile_Hyper_t9", "Hyper", 9.0, EXP2_ATTR_TIERS["Top-Decile"]),
    ]

    cell_m24: dict[str, np.ndarray] = {}
    for c_idx, (cell_label, reg_name, t_pre, z_fixed) in enumerate(cell_specs):
        ss = np.random.SeedSequence([LHS_SIM_SEED, int(c_idx)])
        rng = np.random.default_rng(ss)
        cell_m24[cell_label] = _simulate_batched_lhs_cell(
            bridge_params=bridge_params,
            regime=REGIME_PROFILES[reg_name],
            scales=scales,
            n_dyads_per_draw=dyads_per_cell_draw,
            t_pre=t_pre,
            z_attr_fixed=z_fixed,
            prior_probs=prior_probs,
            rng=rng,
        )

    delta_h2_hypo = cell_m24["H2_Perfect"] - cell_m24["H2_Hypo"]
    delta_h2_hyper = cell_m24["H2_Perfect"] - cell_m24["H2_Hyper"]
    pass_h2_joint = (delta_h2_hypo > 0.0) & (delta_h2_hyper > 0.0)

    delta_h3_hypo = cell_m24["H3_Sub5_Perfect_t9"] - cell_m24["H3_TopDecile_Hypo_t9"]
    delta_h3_hyper = cell_m24["H3_Sub5_Perfect_t9"] - cell_m24["H3_TopDecile_Hyper_t9"]
    pass_h3_joint = (delta_h3_hypo > 0.0) & (delta_h3_hyper > 0.0)

    draws_df = pd.DataFrame(
        {
            "draw_id": np.arange(1, n_draws + 1, dtype=int),
            "scale_alpha_vol": scales[:, 0],
            "scale_delta_vol": scales[:, 1],
            "scale_kappa_pace": scales[:, 2],
            "scale_theta_a": scales[:, 3],
            "scale_gamma": scales[:, 4],
            "M24_H2_Perfect": cell_m24["H2_Perfect"],
            "M24_H2_Hypo": cell_m24["H2_Hypo"],
            "M24_H2_Hyper": cell_m24["H2_Hyper"],
            "Delta_H2_Perfect_minus_Hypo": delta_h2_hypo,
            "Delta_H2_Perfect_minus_Hyper": delta_h2_hyper,
            "Pass_H2_Joint": pass_h2_joint,
            "M24_H3_Sub5_Perfect_t9": cell_m24["H3_Sub5_Perfect_t9"],
            "M24_H3_TopDecile_Hypo_t9": cell_m24["H3_TopDecile_Hypo_t9"],
            "M24_H3_TopDecile_Hyper_t9": cell_m24["H3_TopDecile_Hyper_t9"],
            "Delta_H3_Sub5Perf_minus_TopHypo": delta_h3_hypo,
            "Delta_H3_Sub5Perf_minus_TopHyper": delta_h3_hyper,
            "Pass_H3_Joint": pass_h3_joint,
        }
    )
    draws_df.to_csv(outputs_dir / "lhs_500_draws.csv", index=False)

    h2_joint_pct = float(100.0 * np.mean(pass_h2_joint))
    h3_joint_pct = float(100.0 * np.mean(pass_h3_joint))

    summary = {
        "n_draws": int(n_draws),
        "dyads_per_cell_draw": int(dyads_per_cell_draw),
        "total_lhs_dyads": int(n_draws * dyads_per_cell_draw * len(cell_specs)),
        "scale_bounds": list(LHS_SCALE_BOUNDS),
        "threshold_pct": LHS_PASS_THRESHOLD_PCT,
        "contrasts": {
            "H2_Perfect_minus_Hypo": _summarize_delta_vector(delta_h2_hypo),
            "H2_Perfect_minus_Hyper": _summarize_delta_vector(delta_h2_hyper),
            "H3_Sub5Perf_minus_TopHypo_t9": _summarize_delta_vector(delta_h3_hypo),
            "H3_Sub5Perf_minus_TopHyper_t9": _summarize_delta_vector(delta_h3_hyper),
        },
        "joint_pass_rates": {
            "H2_joint_pass_pct": h2_joint_pct,
            "H2_passes_threshold": bool(h2_joint_pct >= LHS_PASS_THRESHOLD_PCT),
            "H3_joint_pass_pct": h3_joint_pct,
            "H3_passes_threshold": bool(h3_joint_pct >= LHS_PASS_THRESHOLD_PCT),
        },
    }
    return summary, draws_df


def run_full_sensitivity_suite(
    bridge_params: CalibratedBridgeParams,
    outputs_dir: Path = OUTPUTS_DIR,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Execute both Population Prior Sweeps and 500-Draw ±30% LHS Robustness Audit."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    prior_sweeps = run_population_prior_sweeps(bridge_params=bridge_params)
    lhs_summary, lhs_df = run_lhs_robustness_audit(
        bridge_params=bridge_params,
        outputs_dir=outputs_dir,
    )
    payload = {
        "population_prior_sweeps": prior_sweeps,
        "lhs_500_audit": lhs_summary,
    }
    with (outputs_dir / "sensitivity_results.json").open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, allow_nan=False)
    return payload, lhs_df
