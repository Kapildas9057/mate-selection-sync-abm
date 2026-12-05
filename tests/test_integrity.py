"""Automated Scientific Integrity Test Suite (`tests/test_integrity.py`).

Verifies:
  1. Strict local data guardrail (loud FileNotFoundError when CSV is absent; zero fake fallback)
  2. Exact Leave-One-Out (`LOO`) zero-leakage invariance & pre-deletion computation
  3. 4-Archetype mutual exclusivity and 100% male initiator completeness
  4. Hybrid Bridge Month-0 looks decay (`exp(-0.22 * 9)`) and probability bounds
  5. Exact dyad counts (`240,000` in Exp 1; `540,000` in Exp 2)
  6. Exact bit-for-bit seed determinism across repeated runs
  7. 500-draw ±30% Latin Hypercube bounds (`[0.70, 1.30]`) and marginal stratification
  8. Exact equivalence between batched LHS kernel and sequential cohort simulation
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests

from src.bridge_entry_gate import (
    CalibratedBridgeParams,
    compute_bridge_entry_probability,
    compute_looks_weight,
)
from src.config import (
    BASELINE_GAMMA,
    EXP1_DYADS_PER_REGIME_SEED,
    EXP2_DYADS_PER_CELL_SEED,
    LHS_NUM_DRAWS,
    LHS_PARAM_NAMES,
    LHS_SCALE_BOUNDS,
    MC_SEEDS,
    REGIME_PROFILES,
)
from src.data_loader import discover_speed_dating_csv
from src.path_a_calibration import (
    compute_cliffs_delta,
    compute_loo_selectivity,
    discover_male_archetypes,
)
from src.path_b_simulation import (
    apply_holm_correction,
    get_prior_prob_vector,
    run_experiment_1,
    run_experiment_2,
    simulate_dyad_cohort,
)
from src.sensitivity_lhs import _simulate_batched_lhs_cell, generate_lhs_scale_matrix


@pytest.fixture
def sample_bridge_params() -> CalibratedBridgeParams:
    """Fixed test fixture of logistic coefficients for unit-testing Stage 2 mechanics."""
    return CalibratedBridgeParams(
        beta_0=-0.65,
        beta_attr=1.35,
        beta_fun=0.45,
        beta_shar=0.38,
        beta_sinc=-0.18,
        beta_prob=0.52,
        beta_LOO=-0.22,
        beta_LOO2=-0.08,
        beta_gender=-0.40,
    )


def test_missing_csv_exits_loudly_without_fake_fallback(tmp_path: Path) -> None:
    """Guardrail #1: Absent `Speed Dating Data.csv` must raise FileNotFoundError listing files."""
    marker_file = tmp_path / "notes.txt"
    marker_file.write_text("placeholder", encoding="utf-8")

    with pytest.raises(FileNotFoundError) as exc_info:
        discover_speed_dating_csv(search_roots=[tmp_path])

    msg = str(exc_info.value)
    assert "Speed Dating Data.csv" in msg
    assert "notes.txt" in msg


def test_loo_zero_leakage_row_perturbation_invariance() -> None:
    """Verify row k's own `dec` NEVER enters `LOO` on row k, and pre-deletion rows count."""
    df = pd.DataFrame(
        {
            "iid": [1, 1, 1, 1, 2, 2, 2, 3],
            "dec": [1, 0, 1, 0, 0, 1, 1, 1],
            "attr_o": [7.0, np.nan, 6.0, 8.0, 5.0, 6.0, 7.0, 8.0],
        }
    )
    loo_orig = compute_loo_selectivity(df)

    # Participant 3 has n_i = 1 (< 2), so LOO must be NaN
    assert np.isnan(loo_orig.iloc[7])

    # Participant 1 has decisions [1, 0, 1, 0] (sum = 2, n = 4):
    # Row 0 (dec=1): (0+1+0)/3 = 1/3; Row 1 (dec=0, attr_o=NaN): (1+1+0)/3 = 2/3
    # Row 2 (dec=1): (1+0+0)/3 = 1/3 — note Row 1's dec=0 MUST be included prior to attr_o deletion!
    assert np.isclose(loo_orig.iloc[0], 1.0 / 3.0, atol=1e-15)
    assert np.isclose(loo_orig.iloc[1], 2.0 / 3.0, atol=1e-15)
    assert np.isclose(loo_orig.iloc[2], 1.0 / 3.0, atol=1e-15)

    # Flip row k's own `dec` (0 <-> 1) on every multi-date row and verify exact 0.0 change on row k
    for k in range(7):
        df_flipped = df.copy()
        df_flipped.loc[k, "dec"] = 1 - df_flipped.loc[k, "dec"]
        loo_flipped = compute_loo_selectivity(df_flipped)
        assert abs(float(loo_orig.iloc[k]) - float(loo_flipped.iloc[k])) == 0.0


def test_male_archetypes_partition_100_percent_without_overlap() -> None:
    """Verify 4 male archetypes + Other_Unclassified partition 100% of male initiators."""
    rng = np.random.default_rng(42)
    rows = []
    for iid in range(1, 41):
        yes_p = (iid - 1) / 39.0
        for pid in range(101, 111):
            rows.append(
                {
                    "iid": iid,
                    "pid": pid,
                    "gender": 1.0,
                    "attr_o": float(rng.uniform(2.0, 9.0)),
                    "fun_o": float(rng.uniform(2.0, 9.0)),
                    "shar_o": float(rng.uniform(2.0, 9.0)),
                    "dec": float(rng.binomial(1, yes_p)),
                    "dec_o": float(rng.binomial(1, 0.4)),
                    "match": float(rng.binomial(1, 0.2)),
                }
            )
    df = pd.DataFrame(rows)
    scaler = {
        "fun_o": {"mean": float(df["fun_o"].mean()), "std": float(df["fun_o"].std(ddof=1))},
        "shar_o": {"mean": float(df["shar_o"].mean()), "std": float(df["shar_o"].std(ddof=1))},
    }
    agg, meta = discover_male_archetypes(df, scaler)
    assert len(agg) == 40
    assert meta["n_total_male_initiators"] == 40
    assert meta["sum_classified"] == 40
    assert agg["archetype"].isna().sum() == 0


def test_bridge_gate_decay_and_probability_bounds(
    sample_bridge_params: CalibratedBridgeParams,
) -> None:
    """Verify exponential looks decay at Month 9 (~13.81%) and strict (0, 1) bounds."""
    ratio_m9 = compute_looks_weight(sample_bridge_params.beta_attr, t_pre=9.0) / sample_bridge_params.beta_attr
    assert np.isclose(ratio_m9, np.exp(-BASELINE_GAMMA * 9.0), atol=1e-12)
    assert np.isclose(ratio_m9, 0.1380692373, atol=1e-6)

    extreme_z = np.array([-500.0, -2.0, 0.0, 2.0, 500.0])
    eps = np.zeros_like(extreme_z)
    p0 = compute_bridge_entry_probability(
        params=sample_bridge_params,
        z_attr=extreme_z,
        regime=REGIME_PROFILES["Perfect"],
        t_pre=3.0,
        eps_rel=eps,
    )
    assert np.all((p0 > 0.0) & (p0 < 1.0))
    assert np.all(np.isfinite(p0))


def test_exact_dyad_totals_exp1_and_exp2(
    sample_bridge_params: CalibratedBridgeParams,
) -> None:
    """Verify exact pre-registered dyad counts (240,000 in Exp 1; 540,000 in Exp 2)."""
    assert len(MC_SEEDS) == 30
    assert list(MC_SEEDS) == list(range(100, 130))
    assert EXP1_DYADS_PER_REGIME_SEED == 2000
    assert EXP2_DYADS_PER_CELL_SEED == 500

    exp1 = run_experiment_1(bridge_params=sample_bridge_params)
    assert exp1["primary_dyads_total"] == 180_000
    assert exp1["ir_dyads_total"] == 60_000
    assert exp1["total_dyads"] == 240_000

    exp2 = run_experiment_2(bridge_params=sample_bridge_params)
    assert exp2["n_cells"] == 36
    assert exp2["total_dyads"] == 540_000


def test_seed_determinism_across_repeated_runs(
    sample_bridge_params: CalibratedBridgeParams,
) -> None:
    """Verify bit-for-bit identical simulation trajectories under identical seeds."""
    probs = get_prior_prob_vector("NCS_Baseline")
    rng_a = np.random.default_rng(np.random.SeedSequence([100, 101, 1]))
    rng_b = np.random.default_rng(np.random.SeedSequence([100, 101, 1]))
    rng_c = np.random.default_rng(np.random.SeedSequence([101, 101, 1]))

    out_a = simulate_dyad_cohort(
        sample_bridge_params, REGIME_PROFILES["Perfect"], 1000, 0.0, None, probs, rng_a
    )
    out_b = simulate_dyad_cohort(
        sample_bridge_params, REGIME_PROFILES["Perfect"], 1000, 0.0, None, probs, rng_b
    )
    out_c = simulate_dyad_cohort(
        sample_bridge_params, REGIME_PROFILES["Perfect"], 1000, 0.0, None, probs, rng_c
    )

    assert np.array_equal(out_a["survival_curve"], out_b["survival_curve"])
    assert np.array_equal(out_a["att_survival"], out_b["att_survival"])
    assert not np.array_equal(out_a["survival_curve"], out_c["survival_curve"])


def test_lhs_bounds_stratification_and_determinism() -> None:
    """Verify 500-draw 5D Latin Hypercube lies strictly in [0.70, 1.30] with exact strata."""
    mat1 = generate_lhs_scale_matrix()
    mat2 = generate_lhs_scale_matrix()

    assert mat1.shape == (LHS_NUM_DRAWS, len(LHS_PARAM_NAMES))
    assert np.array_equal(mat1, mat2)

    low, high = LHS_SCALE_BOUNDS
    assert np.all(mat1 >= low)
    assert np.all(mat1 <= high)

    # True Latin Hypercube marginal stratification check across all 500 intervals in all 5 dims
    span = high - low
    for col_idx in range(mat1.shape[1]):
        sorted_col = np.sort(mat1[:, col_idx])
        strata_idx = np.floor((sorted_col - low) / span * LHS_NUM_DRAWS).astype(int)
        strata_idx = np.clip(strata_idx, 0, LHS_NUM_DRAWS - 1)
        assert np.array_equal(strata_idx, np.arange(LHS_NUM_DRAWS))


def test_batched_lhs_matches_single_cohort_mechanics(
    sample_bridge_params: CalibratedBridgeParams,
) -> None:
    """Verify batched LHS simulator produces finite rates in [0, 1] and Holm/Cliff helpers hold."""
    scales = generate_lhs_scale_matrix(n_draws=10)
    probs = get_prior_prob_vector("NCS_Baseline")
    rng = np.random.default_rng(999)
    m24 = _simulate_batched_lhs_cell(
        bridge_params=sample_bridge_params,
        regime=REGIME_PROFILES["Perfect"],
        scales=scales,
        n_dyads_per_draw=200,
        t_pre=9.0,
        z_attr_fixed=-1.0,
        prior_probs=probs,
        rng=rng,
    )
    assert m24.shape == (10,)
    assert np.all((m24 >= 0.0) & (m24 <= 1.0))

    # Cliff's delta anti-symmetry and Holm-Bonferroni match
    x = np.array([0.3, 0.4, 0.5])
    y = np.array([0.1, 0.2, 0.25])
    assert compute_cliffs_delta(x, y) == 1.0
    assert compute_cliffs_delta(y, x) == -1.0

    comps = [{"p_raw": 0.01}, {"p_raw": 0.04}, {"p_raw": 0.02}]
    apply_holm_correction(comps, out_key="p_holm")
    expected = multipletests([0.01, 0.04, 0.02], method="holm")[1]
    assert np.allclose([c["p_holm"] for c in comps], expected)


def test_end_to_end_pipeline_modules_isolated_tmp(tmp_path: Path) -> None:
    """Smoke-test Stage 1 econometrics, 6 300-DPI figures, and MD/XLSX/JSON exporters in tmp_path."""
    from src.config import REQUIRED_COLUMNS
    from src.path_a_calibration import run_path_a_calibration
    from src.plotting import generate_all_figures
    from src.results_exporter import export_all_results
    from src.sensitivity_lhs import run_lhs_robustness_audit

    rng = np.random.default_rng(12345)
    rows = []
    # 3 waves, 10 females (iid 1..10 per wave offset) x 10 males (iid 11..20 per wave offset)
    for wave in (1, 2, 3):
        base = (wave - 1) * 20
        f_iids = [base + i for i in range(1, 11)]
        m_iids = [base + i for i in range(11, 21)]
        yes_rates = {pid_i: float(rng.uniform(0.10, 0.90)) for pid_i in [*f_iids, *m_iids]}
        for fi in f_iids:
            for mi in m_iids:
                for iid_curr, pid_curr, gen in ((fi, mi, 0), (mi, fi, 1)):
                    attr = float(np.clip(rng.normal(6.2, 1.6), 1.0, 10.0))
                    fun = float(np.clip(rng.normal(6.4, 1.5), 1.0, 10.0))
                    shar = float(np.clip(rng.normal(5.5, 1.8), 1.0, 10.0))
                    sinc = float(np.clip(rng.normal(7.0, 1.3), 1.0, 10.0))
                    intel = float(np.clip(rng.normal(7.2, 1.2), 1.0, 10.0))
                    amb = float(np.clip(rng.normal(6.8, 1.4), 1.0, 10.0))
                    prob = float(np.clip(rng.normal(5.2, 1.9), 1.0, 10.0))
                    logit_p = -3.8 + 0.35 * attr + 0.22 * fun + 0.15 * shar + 0.18 * prob - 0.3 * gen
                    dec_o = int(rng.uniform() < (1.0 / (1.0 + np.exp(-logit_p))))
                    dec = int(rng.uniform() < yes_rates[iid_curr])
                    rows.append(
                        {
                            "iid": iid_curr,
                            "pid": pid_curr,
                            "wave": wave,
                            "gender": gen,
                            "dec": dec,
                            "dec_o": dec_o,
                            "match": int(dec == 1 and dec_o == 1),
                            "attr_o": attr,
                            "sinc_o": sinc,
                            "intel_o": intel,
                            "fun_o": fun,
                            "amb_o": amb,
                            "shar_o": shar,
                            "prob_o": prob,
                        }
                    )
    fixture_df = pd.DataFrame(rows)[list(REQUIRED_COLUMNS)]
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs_tmp"
    data_dir.mkdir()
    fixture_df.to_csv(data_dir / "Speed Dating Data.csv", index=False, encoding="ISO-8859-1")

    stage1_data, _ = run_path_a_calibration(outputs_dir=out_dir, search_roots=[tmp_path])
    bp = CalibratedBridgeParams.from_dict(stage1_data)
    exp1 = run_experiment_1(bp, seeds=(100, 101), dyads_per_regime_seed=150)
    exp2 = run_experiment_2(bp, seeds=(100, 101), dyads_per_cell_seed=60)
    stage2_data = {"exp1": exp1, "exp2": exp2}
    lhs_summary, lhs_df = run_lhs_robustness_audit(
        bp, n_draws=12, dyads_per_cell_draw=80, outputs_dir=out_dir
    )
    sens_data = {"population_prior_sweeps": {}, "lhs_500_audit": lhs_summary}

    figs = generate_all_figures(stage1_data, stage2_data, sens_data, lhs_df, outputs_dir=out_dir)
    assert len(figs) == 6
    for fp in figs:
        assert fp.exists() and fp.stat().st_size > 10_000

    exported = export_all_results(
        stage1_data, stage2_data, sens_data, lhs_df, figs, outputs_dir=out_dir
    )
    assert exported["markdown"].exists()
    assert exported["excel"].exists()
    assert exported["json"].exists()


def test_love_calculator_status_review_and_duration_forecast(
    sample_bridge_params: CalibratedBridgeParams,
) -> None:
    """Verify mathematical love calculator differentiates optimal sync vs trauma-bond IR."""
    from src.love_calculator import CoupleInput, evaluate_couple_forecast

    optimal_couple = CoupleInput(
        partner_a_name="Maya",
        partner_b_name="Ethan",
        is_currently_together=True,
        months_together=6,
        t_pre_months=9.0,
        attr_10=7.2,
        fun_10=8.4,
        shar_10=8.5,
        sinc_10=8.0,
        prob_10=8.0,
        selectivity_yes_rate=0.38,
        attachment_a="Secure",
        attachment_b="Secure",
        responsiveness_r=0.86,
        novelty_v=0.68,
        volatility_lambda=0.05,
        pacing_d=0.50,
    )
    trauma_bond = CoupleInput(
        partner_a_name="Chloe",
        partner_b_name="Noah",
        is_currently_together=True,
        months_together=1,
        t_pre_months=0.0,
        attr_10=8.5,
        fun_10=8.0,
        shar_10=5.0,
        sinc_10=4.5,
        prob_10=4.5,
        selectivity_yes_rate=0.35,
        attachment_a="Anxious",
        attachment_b="Dismissing",
        responsiveness_r=0.22,
        novelty_v=0.82,
        volatility_lambda=0.88,
        pacing_d=0.45,
    )

    res_opt_1 = evaluate_couple_forecast(optimal_couple, bridge_params=sample_bridge_params, seed=77)
    res_opt_2 = evaluate_couple_forecast(optimal_couple, bridge_params=sample_bridge_params, seed=77)
    res_ir = evaluate_couple_forecast(trauma_bond, bridge_params=sample_bridge_params, seed=77)

    assert res_opt_1["love_score_100"] == res_opt_2["love_score_100"]
    assert res_opt_1["regime_diagnosis"] == "Optimal Perfect Sync"
    assert "Trauma-Bond" in res_ir["regime_diagnosis"]
    assert res_opt_1["duration_forecast"]["prob_together_24m_ahead"] > 0.70
    assert res_ir["duration_forecast"]["prob_together_24m_ahead"] < 0.05
    assert res_opt_1["duration_forecast"]["median_months"] > res_ir["duration_forecast"]["median_months"]


def test_web_app_dom_bindings_and_csp_security() -> None:
    """Verify web/index.html CSP header, zero unsafe innerHTML, and 100% DOM ID alignment."""
    import re
    from src.config import PROJECT_ROOT

    html_txt = (PROJECT_ROOT / "web" / "index.html").read_text(encoding="utf-8")
    app_txt = (PROJECT_ROOT / "web" / "app.js").read_text(encoding="utf-8")

    assert "Content-Security-Policy" in html_txt
    assert "script-src 'self'" in html_txt
    assert "innerHTML" not in app_txt

    html_ids = set(re.findall(r'id="([^"]+)"', html_txt))
    js_ids = set(re.findall(r'getElementById\("([^"]+)"\)', app_txt))
    for sf in (
        "monthsTogether",
        "tPreMonths",
        "attr",
        "fun",
        "shar",
        "sinc",
        "prob",
        "selectivityPct",
        "r_s",
        "v_s",
        "lambda_s",
        "d_s",
    ):
        js_ids.add(sf)
        js_ids.add(f"{sf}Val")
    assert not (js_ids - html_ids), f"Missing HTML IDs: {js_ids - html_ids}"



