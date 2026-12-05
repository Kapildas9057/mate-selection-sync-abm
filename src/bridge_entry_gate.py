"""Hybrid Path A -> Path B Bridge (`src/bridge_entry_gate.py`).

Couples Model 1's empirically calibrated Columbia Speed Dating logistic slopes to
pre-relationship acquaintance duration (`t_pre` in months) via exponential physical-looks
weight decay (`gamma = 0.22`) and linear relational-context amplification.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.config import (
    BASELINE_GAMMA,
    COMPATIBILITY_SHOCK_COEF,
    ETA_CLIP_BOUNDS,
    MALE_INITIATOR_GENDER_CODE,
    OUTPUTS_DIR,
    PRE_REL_REF_MONTHS,
    RegimeProfile,
    SOCIAL_CONTEXT_RAMP,
)


@dataclass(frozen=True)
class CalibratedBridgeParams:
    beta_0: float
    beta_attr: float
    beta_fun: float
    beta_shar: float
    beta_sinc: float
    beta_prob: float
    beta_LOO: float
    beta_LOO2: float
    beta_gender: float

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibratedBridgeParams:
        b = data["bridge_betas"] if "bridge_betas" in data else data
        return cls(
            beta_0=float(b["beta_0"]),
            beta_attr=float(b["beta_attr"]),
            beta_fun=float(b["beta_fun"]),
            beta_shar=float(b["beta_shar"]),
            beta_sinc=float(b["beta_sinc"]),
            beta_prob=float(b["beta_prob"]),
            beta_LOO=float(b["beta_LOO"]),
            beta_LOO2=float(b["beta_LOO2"]),
            beta_gender=float(b["beta_gender"]),
        )

    @classmethod
    def from_json(cls, json_path: Path | None = None) -> CalibratedBridgeParams:
        target = json_path if json_path is not None else (OUTPUTS_DIR / "calibrated_params.json")
        with target.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        return cls.from_dict(payload)


def compute_looks_weight(
    beta_attr: float,
    t_pre: float | np.ndarray,
    gamma: float | np.ndarray = BASELINE_GAMMA,
) -> float | np.ndarray:
    """Exponential acquaintance-duration physical attractiveness decay:
        w_looks(t_pre) = beta_attr * exp(-gamma * t_pre)
    """
    return beta_attr * np.exp(-gamma * t_pre)


def compute_bridge_entry_probability(
    params: CalibratedBridgeParams,
    z_attr: np.ndarray | float,
    regime: RegimeProfile,
    t_pre: float | np.ndarray,
    eps_rel: np.ndarray | float,
    gamma: float | np.ndarray = BASELINE_GAMMA,
) -> np.ndarray:
    """Evaluate calibrated Month-0 relationship entry probability `P_0`.

    Equation:
        eta_0 = beta_0
              + w_looks(t_pre) * z_attr
              + (1.0 + 0.5 * alpha_rel) * [
                    beta_fun*z_fun + beta_shar*z_shar + beta_sinc*z_sinc
                    + beta_prob*z_prob + beta_LOO*z_LOO + beta_LOO2*(z_LOO**2)
                ]
              + (0.65 * alpha_rel) * eps_rel
              + beta_gender * 1.0
        P_0 = 1 / (1 + exp(-clip(eta_0, -20, 20)))
    """
    w_looks = compute_looks_weight(params.beta_attr, t_pre=t_pre, gamma=gamma)
    alpha_rel = np.asarray(t_pre, dtype=float) / PRE_REL_REF_MONTHS

    social_block = (
        params.beta_fun * regime.z_fun
        + params.beta_shar * regime.z_shar
        + params.beta_sinc * regime.z_sinc
        + params.beta_prob * regime.z_prob
        + params.beta_LOO * regime.z_LOO
        + params.beta_LOO2 * (regime.z_LOO ** 2)
    )

    eta_0 = (
        params.beta_0
        + w_looks * z_attr
        + (1.0 + SOCIAL_CONTEXT_RAMP * alpha_rel) * social_block
        + (COMPATIBILITY_SHOCK_COEF * alpha_rel) * eps_rel
        + params.beta_gender * MALE_INITIATOR_GENDER_CODE
    )
    eta_clipped = np.clip(np.asarray(eta_0, dtype=float), ETA_CLIP_BOUNDS[0], ETA_CLIP_BOUNDS[1])
    return 1.0 / (1.0 + np.exp(-eta_clipped))


def evaluate_bridge_gate(
    params: CalibratedBridgeParams,
    z_attr: np.ndarray,
    regime: RegimeProfile,
    t_pre: float,
    rng: np.random.Generator,
    gamma: float | np.ndarray = BASELINE_GAMMA,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw `eps_rel ~ N(0,1)` and `u ~ Uniform(0,1)` to evaluate Month-0 entry."""
    eps_rel = rng.normal(0.0, 1.0, size=z_attr.shape)
    p_0 = compute_bridge_entry_probability(
        params=params,
        z_attr=z_attr,
        regime=regime,
        t_pre=t_pre,
        eps_rel=eps_rel,
        gamma=gamma,
    )
    u = rng.uniform(0.0, 1.0, size=z_attr.shape)
    entered = u < p_0
    return entered, p_0
