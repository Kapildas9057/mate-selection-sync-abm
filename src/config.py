"""Locked mathematical constants, regime vectors, attachment sensitivity matrices, and RNG seeds.

STRICT INTEGRITY RULE:
Do NOT alter locked equations or re-tune parameters after inspecting empirical or simulated outputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

# ---------------------------------------------------------------------------
# Workspace & Output Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT: Final[Path] = PROJECT_ROOT.parent
OUTPUTS_DIR: Final[Path] = PROJECT_ROOT / "outputs"

# ---------------------------------------------------------------------------
# Stage 1 (Path A): Empirical Dataset & Econometric Specifications
# ---------------------------------------------------------------------------
TARGET_CSV_FILENAME: Final[str] = "Speed Dating Data.csv"
RAW_ENCODING: Final[str] = "ISO-8859-1"

EXPECTED_RAW_ROWS: Final[int] = 8378
EXPECTED_RAW_COLS: Final[int] = 195
EXPECTED_UNIQUE_IID: Final[int] = 551
EXPECTED_WAVES: Final[int] = 21

REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "iid",
    "pid",
    "wave",
    "gender",
    "dec",
    "dec_o",
    "match",
    "attr_o",
    "sinc_o",
    "intel_o",
    "fun_o",
    "amb_o",
    "shar_o",
    "prob_o",
)

PARTNER_RATING_COLS: Final[tuple[str, ...]] = (
    "attr_o",
    "fun_o",
    "shar_o",
    "sinc_o",
    "intel_o",
    "amb_o",
    "prob_o",
)

CONTINUOUS_PREDICTORS: Final[tuple[str, ...]] = (
    "attr_o",
    "fun_o",
    "shar_o",
    "sinc_o",
    "intel_o",
    "amb_o",
    "prob_o",
    "LOO",
)

MODEL1_PREDICTORS: Final[tuple[str, ...]] = (
    "z_attr_o",
    "z_fun_o",
    "z_shar_o",
    "z_sinc_o",
    "z_intel_o",
    "z_amb_o",
    "z_prob_o",
    "z_LOO",
    "z_LOO_sq",
    "gender",
)

MODEL3_PREDICTORS: Final[tuple[str, ...]] = (
    "z_attr_o",
    "z_fun_o",
    "z_shar_o",
    "z_sinc_o",
    "z_intel_o",
    "z_amb_o",
    "z_LOO",
    "z_LOO_sq",
    "gender",
)

VIF_LINEAR_PREDICTORS: Final[tuple[str, ...]] = (
    "z_attr_o",
    "z_fun_o",
    "z_shar_o",
    "z_sinc_o",
    "z_intel_o",
    "z_amb_o",
    "z_prob_o",
    "z_LOO",
    "gender",
)

VIF_FLAG_THRESHOLD: Final[float] = 5.0

ARCHETYPE_YES_MIN: Final[float] = 0.20
ARCHETYPE_YES_MAX: Final[float] = 0.70

ARCHETYPE_ORDER: Final[tuple[str, ...]] = (
    "Arch1_HighLooks_OptSync",
    "Arch2_HighLooks_HypoSync",
    "Arch3_Sub5_OptSync",
    "Arch4_Sub5_HyperSync",
    "Other_Unclassified",
)

# ---------------------------------------------------------------------------
# Hybrid Path A -> Path B Bridge Entry Gate Constants
# ---------------------------------------------------------------------------
BASELINE_GAMMA: Final[float] = 0.22  # Retains exp(-0.22 * 9) ≈ 13.81% at Month 9
PRE_REL_REF_MONTHS: Final[float] = 9.0
SOCIAL_CONTEXT_RAMP: Final[float] = 0.50
COMPATIBILITY_SHOCK_COEF: Final[float] = 0.65
ETA_CLIP_BOUNDS: Final[tuple[float, float]] = (-20.0, 20.0)
MALE_INITIATOR_GENDER_CODE: Final[float] = 1.0


# ---------------------------------------------------------------------------
# Stage 2 (Path B): Synchronization Regimes & Adult Attachment Matrix
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RegimeProfile:
    name: str
    z_LOO: float
    z_fun: float
    z_shar: float
    z_sinc: float
    z_prob: float
    r_s: float
    v_s: float
    lambda_s: float
    d_s: float


REGIME_PROFILES: Final[dict[str, RegimeProfile]] = {
    "Hypo": RegimeProfile(
        name="Hypo",
        z_LOO=-1.40,
        z_fun=-0.40,
        z_shar=-0.10,
        z_sinc=-0.20,
        z_prob=-0.60,
        r_s=0.22,
        v_s=0.25,
        lambda_s=0.45,
        d_s=0.15,
    ),
    "Perfect": RegimeProfile(
        name="Perfect",
        z_LOO=-0.15,
        z_fun=+0.55,
        z_shar=+0.60,
        z_sinc=+0.75,
        z_prob=+0.35,
        r_s=0.85,
        v_s=0.65,
        lambda_s=0.05,
        d_s=0.55,
    ),
    "Hyper": RegimeProfile(
        name="Hyper",
        z_LOO=+1.40,
        z_fun=+0.10,
        z_shar=0.00,
        z_sinc=-0.35,
        z_prob=+1.10,
        r_s=0.45,
        v_s=0.30,
        lambda_s=0.70,
        d_s=0.90,
    ),
    "IR": RegimeProfile(
        name="IR",
        z_LOO=-0.60,
        z_fun=+0.70,
        z_shar=+0.10,
        z_sinc=-0.60,
        z_prob=-0.40,
        r_s=0.20,
        v_s=0.80,
        lambda_s=0.90,
        d_s=0.40,
    ),
}


@dataclass(frozen=True)
class AttachmentParams:
    name: str
    g_resp: float
    alpha_vol: float
    delta_vol: float
    kappa_pace: float
    theta_a: float


ATTACHMENT_ORDER: Final[tuple[str, ...]] = (
    "Secure",
    "Dismissing",
    "Anxious",
    "Fearful",
)

ATTACHMENT_MATRIX: Final[dict[str, AttachmentParams]] = {
    "Secure": AttachmentParams(
        name="Secure",
        g_resp=0.18,
        alpha_vol=-0.10,
        delta_vol=0.45,
        kappa_pace=0.08,
        theta_a=0.42,
    ),
    "Dismissing": AttachmentParams(
        name="Dismissing",
        g_resp=0.10,
        alpha_vol=-0.05,
        delta_vol=0.30,
        kappa_pace=0.35,
        theta_a=0.46,
    ),
    "Anxious": AttachmentParams(
        name="Anxious",
        g_resp=0.20,
        alpha_vol=+0.34,
        delta_vol=0.28,
        kappa_pace=0.02,
        theta_a=0.35,
    ),
    "Fearful": AttachmentParams(
        name="Fearful",
        g_resp=0.12,
        alpha_vol=+0.15,
        delta_vol=0.40,
        kappa_pace=0.28,
        theta_a=0.44,
    ),
}

POPULATION_PRIORS: Final[dict[str, dict[str, float]]] = {
    "NCS_Baseline": {
        "Secure": 0.58,
        "Dismissing": 0.22,
        "Anxious": 0.14,
        "Fearful": 0.06,
    },
    "Young_Cohort_15_24": {
        "Secure": 0.50,
        "Dismissing": 0.23,
        "Anxious": 0.19,
        "Fearful": 0.08,
    },
    "Higher_Preoccupied_Cultural": {
        "Secure": 0.48,
        "Dismissing": 0.19,
        "Anxious": 0.24,
        "Fearful": 0.09,
    },
}

# ---------------------------------------------------------------------------
# Stage 2 Monthly Neurobiological Dynamics Constants (t = 1..24)
# ---------------------------------------------------------------------------
HORIZON_MONTHS: Final[int] = 24

P_INIT_INTERCEPT: Final[float] = 0.55
P_INIT_ATTR_SLOPE: Final[float] = 0.15
P_INIT_NOISE_SD: Final[float] = 0.08
P_INIT_BOUNDS: Final[tuple[float, float]] = (0.10, 1.00)
I_INIT: Final[float] = 0.20
C_INIT: Final[float] = 0.15

HABITUATION_EARLY: Final[float] = 0.045  # t <= 12
HABITUATION_LATE: Final[float] = 0.070   # t > 12
HABITUATION_CLIFF_MONTH: Final[int] = 12

VOL_MOD_EARLY: Final[float] = 1.00       # t <= 6
VOL_MOD_LATE: Final[float] = 0.25        # t > 6
UTILITY_SHIFT_MONTH: Final[int] = 6

PACE_THRESHOLD: Final[float] = 0.55
PACE_EARLY_MONTH: Final[int] = 4
PACE_MULT_EARLY: Final[float] = 1.00     # t <= 4
PACE_MULT_LATE: Final[float] = 0.20      # t > 4

EPS_P_SD: Final[float] = 0.04
EPS_I_SD: Final[float] = 0.03
EPS_C_SD: Final[float] = 0.03

PASSION_NOVELTY_COEF: Final[float] = 0.055
INTIMACY_VOL_PENALTY: Final[float] = 0.12
INTIMACY_PACE_PENALTY: Final[float] = 0.50
CONFLICT_INTIMACY_DAMPING: Final[float] = 0.10

UTILITY_WEIGHTS_EARLY: Final[tuple[float, float, float]] = (0.65, 0.35, -0.60)
UTILITY_WEIGHTS_LATE: Final[tuple[float, float, float]] = (0.30, 0.70, -0.60)

# ---------------------------------------------------------------------------
# Monte Carlo Experimental Grids & Deterministic Seeds
# ---------------------------------------------------------------------------
MC_SEEDS: Final[tuple[int, ...]] = tuple(range(100, 130))  # 30 fixed seeds: 100..129

EXP1_PRIMARY_REGIMES: Final[tuple[str, ...]] = ("Hypo", "Perfect", "Hyper")
EXP1_ALL_REGIMES: Final[tuple[str, ...]] = ("Hypo", "Perfect", "Hyper", "IR")
EXP1_DYADS_PER_REGIME_SEED: Final[int] = 2000  # 180,000 primary + 60,000 IR = 240,000 total
EXP1_T_PRE: Final[float] = 0.0

EXP2_ATTR_TIERS: Final[dict[str, float]] = {
    "Sub-5": -1.0,
    "Average": 0.0,
    "Top-Decile": 1.3,
}
EXP2_ATTR_ORDER: Final[tuple[str, ...]] = ("Sub-5", "Average", "Top-Decile")
EXP2_REGIMES: Final[tuple[str, ...]] = ("Hypo", "Perfect", "Hyper")
EXP2_T_PRE_GRID: Final[tuple[int, ...]] = (0, 3, 6, 9)
EXP2_DYADS_PER_CELL_SEED: Final[int] = 500  # 3 * 3 * 4 * 500 * 30 = 540,000 total

# ---------------------------------------------------------------------------
# Anti-Circularity Latin Hypercube Sensitivity Constants
# ---------------------------------------------------------------------------
LHS_PARAM_NAMES: Final[tuple[str, ...]] = (
    "alpha_vol",
    "delta_vol",
    "kappa_pace",
    "theta_a",
    "gamma",
)
LHS_NUM_DRAWS: Final[int] = 500
LHS_SCALE_BOUNDS: Final[tuple[float, float]] = (0.70, 1.30)
LHS_DYADS_PER_CELL_DRAW: Final[int] = 1000
LHS_PASS_THRESHOLD_PCT: Final[float] = 90.0

LHS_QMC_SEED: Final[int] = 20260501
LHS_SIM_SEED: Final[int] = 20260502
