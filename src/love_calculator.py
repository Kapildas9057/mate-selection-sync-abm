"""Empirically Calibrated Love Calculator, Present Status Review & Duration Forecaster.

Uses the locked Stage 1 Columbia Speed Dating logistic parameters (`calibrated_params.json`),
the Hybrid Path A -> Path B acquaintance-decay bridge gate, and a 60-month extension of the
Stage 2 neurobiological multi-attachment difference equations to:
  1. Compute calibrated initial spark / Month-0 relationship entry probability (`P_0`)
  2. Audit present relationship status (`P_t`, `I_t`, `C_t`, utility margin `U_t - theta_a`, regime diagnosis)
  3. Predict whether a couple stays together and expected relationship duration (median & IQR months)
     across a deterministic 1,000-trajectory Monte Carlo ensemble.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.bridge_entry_gate import CalibratedBridgeParams, compute_bridge_entry_probability
from src.config import (
    ATTACHMENT_MATRIX,
    BASELINE_GAMMA,
    CONFLICT_INTIMACY_DAMPING,
    C_INIT,
    EPS_C_SD,
    EPS_I_SD,
    EPS_P_SD,
    HABITUATION_CLIFF_MONTH,
    HABITUATION_EARLY,
    HABITUATION_LATE,
    INTIMACY_PACE_PENALTY,
    INTIMACY_VOL_PENALTY,
    I_INIT,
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
    RegimeProfile,
    UTILITY_SHIFT_MONTH,
    UTILITY_WEIGHTS_EARLY,
    UTILITY_WEIGHTS_LATE,
    VOL_MOD_EARLY,
    VOL_MOD_LATE,
)

# Archival Columbia Speed Dating standardization moments (N_clean = 6,962)
COLUMBIA_MOMENTS: dict[str, tuple[float, float]] = {
    "attr_o": (6.191985, 1.948175),
    "fun_o": (6.395863, 1.956091),
    "shar_o": (5.458130, 2.146247),
    "sinc_o": (7.163100, 1.740872),
    "prob_o": (5.254022, 2.142661),
    "LOO": (0.422093, 0.254787),
}


@dataclass(frozen=True)
class CoupleInput:
    partner_a_name: str = "Partner A"
    partner_b_name: str = "Partner B"
    is_currently_together: bool = True
    months_together: int = 4
    t_pre_months: float = 3.0
    # Raw 1-10 Columbia partner perception scales & selectivity (0-1)
    attr_10: float = 7.2
    fun_10: float = 7.6
    shar_10: float = 7.0
    sinc_10: float = 7.8
    prob_10: float = 7.2
    selectivity_yes_rate: float = 0.38
    # Attachment & Stage 2 dyadic interaction parameters in [0, 1]
    attachment_a: str = "Secure"
    attachment_b: str = "Secure"
    responsiveness_r: float = 0.78
    novelty_v: float = 0.65
    volatility_lambda: float = 0.12
    pacing_d: float = 0.50


def blend_dyadic_attachment(att_a: str, att_b: str) -> dict[str, float]:
    """Compute dyadic attachment sensitivity parameters from Partner A & B styles."""
    pa = ATTACHMENT_MATRIX[att_a]
    pb = ATTACHMENT_MATRIX[att_b]
    return {
        "g_resp": 0.5 * (pa.g_resp + pb.g_resp),
        "alpha_vol": 0.5 * (pa.alpha_vol + pb.alpha_vol),
        "delta_vol": 0.5 * (pa.delta_vol + pb.delta_vol),
        "kappa_pace": max(pa.kappa_pace, pb.kappa_pace) * 0.65 + 0.35 * min(pa.kappa_pace, pb.kappa_pace),
        "theta_a": max(pa.theta_a, pb.theta_a) * 0.60 + 0.40 * min(pa.theta_a, pb.theta_a),
    }


def diagnose_synchronization_regime(inp: CoupleInput) -> str:
    """Classify the couple's behavioral synchronization regime from Stage 1 & 2 cues."""
    if inp.volatility_lambda >= 0.60 and inp.novelty_v >= 0.62 and inp.responsiveness_r <= 0.45:
        return "Intermittent Reinforcement (Trauma-Bond Alert)"
    if inp.volatility_lambda >= 0.50 or (inp.pacing_d > 0.72 and inp.selectivity_yes_rate > 0.70):
        return "Hyper-Sync (Over-Paced / High Volatility)"
    if inp.responsiveness_r < 0.42 and inp.novelty_v < 0.45:
        return "Hypo-Sync (Emotional Under-Investment)"
    if inp.responsiveness_r >= 0.65 and inp.volatility_lambda <= 0.25:
        return "Optimal Perfect Sync"
    return "Transitional / Mixed Synchronization"


def evaluate_couple_forecast(
    inp: CoupleInput,
    bridge_params: CalibratedBridgeParams | None = None,
    horizon_months: int = 60,
    n_trajectories: int = 1000,
    seed: int = 202612,
) -> dict[str, Any]:
    """Run deterministic 1,000-trajectory forecast for love score, status review & duration."""
    bp = bridge_params or CalibratedBridgeParams.from_json(OUTPUTS_DIR / "calibrated_params.json")
    rng = np.random.default_rng(seed)

    def _z(col: str, val: float) -> float:
        mu, sd = COLUMBIA_MOMENTS[col]
        return float((val - mu) / sd)

    z_attr = _z("attr_o", inp.attr_10)
    z_fun = _z("fun_o", inp.fun_10)
    z_shar = _z("shar_o", inp.shar_10)
    z_sinc = _z("sinc_o", inp.sinc_10)
    z_prob = _z("prob_o", inp.prob_10)
    z_loo = _z("LOO", inp.selectivity_yes_rate)

    custom_reg = RegimeProfile(
        name="CoupleCustom",
        z_LOO=z_loo,
        z_fun=z_fun,
        z_shar=z_shar,
        z_sinc=z_sinc,
        z_prob=z_prob,
        r_s=float(np.clip(inp.responsiveness_r, 0.0, 1.0)),
        v_s=float(np.clip(inp.novelty_v, 0.0, 1.0)),
        lambda_s=float(np.clip(inp.volatility_lambda, 0.0, 1.0)),
        d_s=float(np.clip(inp.pacing_d, 0.0, 1.0)),
    )

    eps_rel = rng.normal(0.0, 1.0, size=n_trajectories)
    p0_vec = compute_bridge_entry_probability(
        params=bp,
        z_attr=z_attr,
        regime=custom_reg,
        t_pre=float(inp.t_pre_months),
        eps_rel=eps_rel,
        gamma=BASELINE_GAMMA,
    )
    entry_prob_p0 = float(np.mean(p0_vec))

    att = blend_dyadic_attachment(inp.attachment_a, inp.attachment_b)
    t_curr = max(0, int(inp.months_together)) if inp.is_currently_together else 0
    total_horizon = max(horizon_months, t_curr + 36)

    if inp.is_currently_together:
        active = np.ones(n_trajectories, dtype=bool)
    else:
        active = rng.uniform(0.0, 1.0, size=n_trajectories) < p0_vec

    P = np.clip(
        P_INIT_INTERCEPT
        + P_INIT_ATTR_SLOPE * z_attr
        + rng.normal(0.0, P_INIT_NOISE_SD, size=n_trajectories),
        P_INIT_BOUNDS[0],
        P_INIT_BOUNDS[1],
    )
    I = np.full(n_trajectories, I_INIT, dtype=float)
    C = np.full(n_trajectories, C_INIT, dtype=float)

    survival_curve = np.zeros(total_horizon + 1, dtype=float)
    mean_P = np.zeros(total_horizon + 1, dtype=float)
    mean_I = np.zeros(total_horizon + 1, dtype=float)
    mean_C = np.zeros(total_horizon + 1, dtype=float)
    mean_U = np.zeros(total_horizon + 1, dtype=float)

    survival_curve[0] = float(np.mean(active))
    mean_P[0] = float(np.mean(P))
    mean_I[0] = float(np.mean(I))
    mean_C[0] = float(np.mean(C))
    mean_U[0] = float(
        UTILITY_WEIGHTS_EARLY[0] * mean_P[0]
        + UTILITY_WEIGHTS_EARLY[1] * mean_I[0]
        + UTILITY_WEIGHTS_EARLY[2] * mean_C[0]
    )

    breakup_month = np.full(n_trajectories, float(total_horizon), dtype=float)
    breakup_month[~active] = 0.0
    pace_excess = max(0.0, custom_reg.d_s - PACE_THRESHOLD)

    for t in range(1, total_horizon + 1):
        h_t = HABITUATION_EARLY if t <= HABITUATION_CLIFF_MONTH else HABITUATION_LATE
        m_t = VOL_MOD_EARLY if t <= UTILITY_SHIFT_MONTH else VOL_MOD_LATE
        pace_mult = PACE_MULT_EARLY if t <= PACE_EARLY_MONTH else PACE_MULT_LATE
        phi_pace = att["kappa_pace"] * pace_excess * pace_mult

        P = np.clip(
            P
            - h_t
            + PASSION_NOVELTY_COEF * custom_reg.v_s
            + att["alpha_vol"] * custom_reg.lambda_s * m_t
            + rng.normal(0.0, EPS_P_SD, size=n_trajectories),
            0.0,
            1.0,
        )
        I = np.clip(
            I
            + att["g_resp"] * custom_reg.r_s
            - INTIMACY_VOL_PENALTY * custom_reg.lambda_s
            - INTIMACY_PACE_PENALTY * phi_pace
            + rng.normal(0.0, EPS_I_SD, size=n_trajectories),
            0.0,
            1.0,
        )
        C = np.clip(
            C
            + att["delta_vol"] * custom_reg.lambda_s
            + phi_pace
            - CONFLICT_INTIMACY_DAMPING * I
            + rng.normal(0.0, EPS_C_SD, size=n_trajectories),
            0.0,
            1.0,
        )

        w_p, w_i, w_c = UTILITY_WEIGHTS_EARLY if t <= UTILITY_SHIFT_MONTH else UTILITY_WEIGHTS_LATE
        U_t = w_p * P + w_i * I + w_c * C

        # If already together for `t_curr` months, condition on survival up through `t_curr`
        if inp.is_currently_together and t <= t_curr:
            still_alive = np.ones(n_trajectories, dtype=bool)
        else:
            still_alive = active & (U_t >= att["theta_a"])
            newly_broken = active & (~still_alive)
            breakup_month[newly_broken] = float(t)
            active = still_alive

        survival_curve[t] = float(np.mean(active))
        mean_P[t] = float(np.mean(P))
        mean_I[t] = float(np.mean(I))
        mean_C[t] = float(np.mean(C))
        mean_U[t] = float(np.mean(U_t))

    idx_now = min(t_curr, total_horizon)
    idx_m12 = min(t_curr + 12, total_horizon)
    idx_m24 = min(t_curr + 24, total_horizon)
    idx_m60 = min(60, total_horizon)

    surv_24_ahead = float(survival_curve[idx_m24])
    surv_60_total = float(survival_curve[idx_m60])

    # Duration percentiles among relationships that start (or are currently active)
    valid_durs = breakup_month[breakup_month > 0.0] if not inp.is_currently_together else breakup_month
    if valid_durs.size > 0:
        q25_d, med_d, q75_d = np.percentile(valid_durs, [25.0, 50.0, 75.0])
    else:
        q25_d, med_d, q75_d = 0.0, 0.0, 0.0

    curr_u = float(mean_U[idx_now])
    safety_margin = curr_u - att["theta_a"]

    # Composite 0-100 calibrated love & synchronization score
    utility_norm = float(np.clip((curr_u - 0.15) / 0.70, 0.0, 1.0))
    love_score_100 = float(
        np.clip(
            100.0 * (0.30 * entry_prob_p0 + 0.45 * surv_24_ahead + 0.25 * utility_norm),
            1.0,
            99.4,
        )
    )

    if surv_24_ahead >= 0.65:
        together_verdict = "LIKELY TO STAY TOGETHER (ENDURING BOND)"
    elif surv_24_ahead >= 0.30:
        together_verdict = "CONDITIONAL STABILITY (CALIBRATION SENSITIVE)"
    else:
        together_verdict = "HIGH BREAKUP RISK WITHOUT INTERVENTION"

    return {
        "love_score_100": love_score_100,
        "entry_probability_p0": entry_prob_p0,
        "looks_weight_retained_pct": float(100.0 * np.exp(-BASELINE_GAMMA * inp.t_pre_months)),
        "regime_diagnosis": diagnose_synchronization_regime(inp),
        "together_verdict": together_verdict,
        "present_status": {
            "month_index": idx_now,
            "passion_P": float(mean_P[idx_now]),
            "intimacy_I": float(mean_I[idx_now]),
            "conflict_C": float(mean_C[idx_now]),
            "utility_U": curr_u,
            "breakup_threshold_theta": att["theta_a"],
            "safety_margin": safety_margin,
        },
        "duration_forecast": {
            "median_months": float(med_d),
            "q25_months": float(q25_d),
            "q75_months": float(q75_d),
            "censored_beyond_horizon": bool(med_d >= total_horizon),
            "prob_together_12m_ahead": float(survival_curve[idx_m12]),
            "prob_together_24m_ahead": surv_24_ahead,
            "prob_together_month_60": surv_60_total,
        },
        "trajectories": {
            "survival": [float(v) for v in survival_curve[:61]],
            "passion": [float(v) for v in mean_P[:61]],
            "intimacy": [float(v) for v in mean_I[:61]],
            "conflict": [float(v) for v in mean_C[:61]],
            "utility": [float(v) for v in mean_U[:61]],
        },
    }
