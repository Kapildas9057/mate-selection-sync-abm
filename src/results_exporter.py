"""Standalone Results Exporter (`src/results_exporter.py`).

Generates:
  1. `outputs/RESULTS_OBTAINED.md`   — Comprehensive scientific report with Tables R1–R5 & abstract snippet
  2. `outputs/RESULTS_OBTAINED.xlsx` — Multi-tab formatted Excel workbook
  3. `outputs/results_all.json`      — Complete machine-readable JSON archive (strictly zero NaN/Inf)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

from src.config import (
    ARCHETYPE_ORDER,
    ATTACHMENT_ORDER,
    EXP1_ALL_REGIMES,
    MODEL1_PREDICTORS,
    OUTPUTS_DIR,
    PROJECT_ROOT,
)
from src.path_a_calibration import sanitize_repo_path


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def evaluate_hypothesis_scorecard(
    stage1_data: dict[str, Any],
    stage2_data: dict[str, Any],
    sensitivity_data: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Evaluate pre-registered H1, H2, and H3 strictly from computed statistics."""
    m1_c = stage1_data["model1_primary"]["coefficients"]
    m3_c = stage1_data["model3_no_prob_o"]["coefficients"]
    mwu_arch = stage1_data["male_archetype_discovery"]["mann_whitney_tests"]

    # --- H1 Evaluation (Stage 1 Empirical Calibration & Real Male Archetype Discovery) ---
    sync_slopes_sig = (
        m1_c["z_attr_o"]["beta"] > 0
        and m1_c["z_attr_o"]["p_value"] < 0.05
        and m1_c["z_fun_o"]["beta"] > 0
        and m1_c["z_fun_o"]["p_value"] < 0.05
        and m1_c["z_shar_o"]["beta"] > 0
        and m1_c["z_shar_o"]["p_value"] < 0.05
    )
    selectivity_m1_sig = (
        (m1_c["z_LOO"]["beta"] < 0 and m1_c["z_LOO"]["p_value"] < 0.05)
        or (m1_c["z_LOO_sq"]["beta"] < 0 and m1_c["z_LOO_sq"]["p_value"] < 0.05)
    )
    selectivity_m3_sig = (
        (m3_c["z_LOO"]["beta"] < 0 and m3_c["z_LOO"]["p_value"] < 0.05)
        or (m3_c["z_LOO_sq"]["beta"] < 0 and m3_c["z_LOO_sq"]["p_value"] < 0.05)
    )
    arch3_beats_arch2 = (
        mwu_arch["Arch3_vs_Arch2"]["diff_pct_pts"] > 0
        and mwu_arch["Arch3_vs_Arch2"]["p_two_sided"] < 0.05
    )
    arch3_beats_arch4 = (
        mwu_arch["Arch3_vs_Arch4"]["diff_pct_pts"] > 0
        and mwu_arch["Arch3_vs_Arch4"]["p_two_sided"] < 0.05
    )

    if sync_slopes_sig and selectivity_m1_sig and arch3_beats_arch2 and arch3_beats_arch4:
        h1_verdict = "SUPPORTED"
    elif sync_slopes_sig or selectivity_m1_sig or selectivity_m3_sig or arch3_beats_arch2 or arch3_beats_arch4:
        h1_verdict = "PARTIALLY SUPPORTED"
    else:
        h1_verdict = "NOT SUPPORTED"

    h1_rationale = (
        f"Model 1 fun/shared-interest sync slopes positive & significant={sync_slopes_sig} "
        f"(β_fun={m1_c['z_fun_o']['beta']:+.3f}, p={_fmt_p(m1_c['z_fun_o']['p_value'])}; "
        f"β_shar={m1_c['z_shar_o']['beta']:+.3f}, p={_fmt_p(m1_c['z_shar_o']['p_value'])}); "
        f"LOO penalty sig in M1={selectivity_m1_sig} (β_LOO={m1_c['z_LOO']['beta']:+.3f}, p={_fmt_p(m1_c['z_LOO']['p_value'])}; "
        f"β_LOO²={m1_c['z_LOO_sq']['beta']:+.3f}, p={_fmt_p(m1_c['z_LOO_sq']['p_value'])}), "
        f"M3(no prob_o)={selectivity_m3_sig}; "
        f"4-min cold-date Archetype tests: Arch3>Arch2={arch3_beats_arch2} "
        f"(Δ={mwu_arch['Arch3_vs_Arch2']['diff_pct_pts']:+.2f} pp, p={_fmt_p(mwu_arch['Arch3_vs_Arch2']['p_two_sided'])}), "
        f"Arch3>Arch4={arch3_beats_arch4} "
        f"(Δ={mwu_arch['Arch3_vs_Arch4']['diff_pct_pts']:+.2f} pp, p={_fmt_p(mwu_arch['Arch3_vs_Arch4']['p_two_sided'])})."
    )

    # --- H2 Evaluation (Stage 2 Exp 1 24-Month Synchronization Survival Dominance) ---
    h2_tests = {
        f"{t['label_x']}_vs_{t['label_y']}": t for t in stage2_data["exp1"]["h2_tests"]
    }
    c_perf_hypo = h2_tests["Perfect_vs_Hypo"]
    c_perf_hyper = h2_tests["Perfect_vs_Hyper"]
    lhs_joint = sensitivity_data["lhs_500_audit"]["joint_pass_rates"]

    h2_hypo_ok = c_perf_hypo["diff"] > 0 and c_perf_hypo["p_holm_primary"] < 0.05
    h2_hyper_ok = c_perf_hyper["diff"] > 0 and c_perf_hyper["p_holm_primary"] < 0.05
    h2_lhs_ok = bool(lhs_joint["H2_passes_threshold"])

    if h2_hypo_ok and h2_hyper_ok and h2_lhs_ok:
        h2_verdict = "SUPPORTED"
    elif h2_hypo_ok or h2_hyper_ok:
        h2_verdict = "PARTIALLY SUPPORTED"
    else:
        h2_verdict = "NOT SUPPORTED"

    h2_rationale = (
        f"Perfect vs Hypo M24 Δ={c_perf_hypo['diff_pct_pts']:+.2f} pp "
        f"(Holm p={_fmt_p(c_perf_hypo['p_holm_primary'])}, Cliff's δ={c_perf_hypo['cliffs_delta']:+.3f}); "
        f"Perfect vs Hyper M24 Δ={c_perf_hyper['diff_pct_pts']:+.2f} pp "
        f"(Holm p={_fmt_p(c_perf_hyper['p_holm_primary'])}, Cliff's δ={c_perf_hyper['cliffs_delta']:+.3f}); "
        f"500-draw ±30% LHS joint pass rate={lhs_joint['H2_joint_pass_pct']:.1f}% (threshold ≥90.0%)."
    )

    # --- H3 Evaluation (Stage 2 Exp 2 Month-9 Acquaintance Crossover) ---
    h3_t9 = {c["comparator"]: c for c in stage2_data["exp2"]["h3_focal_t9_tests"]}
    t9_hypo = h3_t9["Top-Decile + Hypo"]
    t9_hyper = h3_t9["Top-Decile + Hyper"]

    h3_hypo_ok = t9_hypo["diff"] > 0 and t9_hypo["p_holm_t9"] < 0.05
    h3_hyper_ok = t9_hyper["diff"] > 0 and t9_hyper["p_holm_t9"] < 0.05
    h3_lhs_ok = bool(lhs_joint["H3_passes_threshold"])

    if h3_hypo_ok and h3_hyper_ok and h3_lhs_ok:
        h3_verdict = "SUPPORTED"
    elif h3_hypo_ok or h3_hyper_ok:
        h3_verdict = "PARTIALLY SUPPORTED"
    else:
        h3_verdict = "NOT SUPPORTED"

    h3_rationale = (
        f"At t_pre=9 mo: Sub-5+Perfect vs Top-Decile+Hypo M24 Δ={t9_hypo['diff_pct_pts']:+.2f} pp "
        f"(Holm p={_fmt_p(t9_hypo['p_holm_t9'])}, Cliff's δ={t9_hypo['cliffs_delta']:+.3f}); "
        f"Sub-5+Perfect vs Top-Decile+Hyper M24 Δ={t9_hyper['diff_pct_pts']:+.2f} pp "
        f"(Holm p={_fmt_p(t9_hyper['p_holm_t9'])}, Cliff's δ={t9_hyper['cliffs_delta']:+.3f}); "
        f"500-draw ±30% LHS joint pass rate={lhs_joint['H3_joint_pass_pct']:.1f}% (threshold ≥90.0%)."
    )

    return {
        "H1": {
            "hypothesis": "Empirical Stage-1 Behavioral Sync, Selectivity & Real Male Archetypes",
            "verdict": h1_verdict,
            "rationale": h1_rationale,
        },
        "H2": {
            "hypothesis": "24-Month Dyadic Survival Superiority of Perfect Synchronization",
            "verdict": h2_verdict,
            "rationale": h2_rationale,
        },
        "H3": {
            "hypothesis": "Acquaintance-Duration Crossover (Sub-5 + Perfect Overtakes Top-Decile + Hypo/Hyper at t_pre=9)",
            "verdict": h3_verdict,
            "rationale": h3_rationale,
        },
    }


def _build_abstract_snippet(
    stage1_data: dict[str, Any],
    stage2_data: dict[str, Any],
    sensitivity_data: dict[str, Any],
    scorecard: dict[str, dict[str, Any]],
) -> str:
    m1 = stage1_data["model1_primary"]
    c1 = m1["coefficients"]
    exp1 = stage2_data["exp1"]
    exp2 = stage2_data["exp2"]
    lhs = sensitivity_data["lhs_500_audit"]["joint_pass_rates"]

    perf_m24 = 100.0 * exp1["regimes"]["Perfect"]["M24"]["mean"]
    hypo_m24 = 100.0 * exp1["regimes"]["Hypo"]["M24"]["mean"]
    hyper_m24 = 100.0 * exp1["regimes"]["Hyper"]["M24"]["mean"]
    ir_m24 = 100.0 * exp1["regimes"]["IR"]["M24"]["mean"]

    sub5_t9 = 100.0 * exp2["cell_lookup"]["Sub-5__Perfect__t9"]["M24"]["mean"]
    top_hypo_t9 = 100.0 * exp2["cell_lookup"]["Top-Decile__Hypo__t9"]["M24"]["mean"]
    top_hyper_t9 = 100.0 * exp2["cell_lookup"]["Top-Decile__Hyper__t9"]["M24"]["mean"]

    return (
        f"Calibrating participant-clustered logistic regressions on archival Columbia Speed Dating encounters "
        f"(N = {m1['n_clean']:,} dyadic observations across {m1['n_participants']} participants; McFadden R² = {m1['mcfadden_pseudo_r2']:.3f}), "
        f"partner-perceived attractiveness (β = {c1['z_attr_o']['beta']:+.3f}, OR = {c1['z_attr_o']['odds_ratio']:.2f}, p = {_fmt_p(c1['z_attr_o']['p_value'])}), "
        f"conversational playfulness (β = {c1['z_fun_o']['beta']:+.3f}, OR = {c1['z_fun_o']['odds_ratio']:.2f}, p = {_fmt_p(c1['z_fun_o']['p_value'])}), "
        f"shared interests (β = {c1['z_shar_o']['beta']:+.3f}, OR = {c1['z_shar_o']['odds_ratio']:.2f}, p = {_fmt_p(c1['z_shar_o']['p_value'])}), "
        f"and expected reciprocity (β = {c1['z_prob_o']['beta']:+.3f}, OR = {c1['z_prob_o']['odds_ratio']:.2f}, p = {_fmt_p(c1['z_prob_o']['p_value'])}) "
        f"jointly governed initial entry, alongside initiator selectivity (β_LOO = {c1['z_LOO']['beta']:+.3f}, p = {_fmt_p(c1['z_LOO']['p_value'])}; "
        f"H1: {scorecard['H1']['verdict']}). Propagating these calibrated entry gates across 780,000 simulated 24-month dyads "
        f"(30 Monte Carlo seeds), Perfect behavioral synchronization achieved {perf_m24:.2f}% unconditional 24-month survival versus "
        f"{hypo_m24:.2f}% under Hypo-sync, {hyper_m24:.2f}% under Hyper-sync, and {ir_m24:.2f}% under Intermittent Reinforcement "
        f"(H2: {scorecard['H2']['verdict']}; 500-draw ±30% LHS pass rate = {lhs['H2_joint_pass_pct']:.1f}%). "
        f"At 9 months of pre-dating acquaintance, Sub-5 + Perfect synchronization reached {sub5_t9:.2f}% Month-24 survival compared to "
        f"{top_hypo_t9:.2f}% for Top-Decile + Hypo-sync and {top_hyper_t9:.2f}% for Top-Decile + Hyper-sync "
        f"(H3: {scorecard['H3']['verdict']}; LHS pass rate = {lhs['H3_joint_pass_pct']:.1f}%)."
    )


def build_markdown_report(
    stage1_data: dict[str, Any],
    stage2_data: dict[str, Any],
    sensitivity_data: dict[str, Any],
    scorecard: dict[str, dict[str, Any]],
    abstract_snippet: str,
) -> str:
    """Build complete `RESULTS_OBTAINED.md` scientific report."""
    audit = stage1_data["dataset_audit"]
    sample = stage1_data["sample_summary"]
    m1 = stage1_data["model1_primary"]
    m2 = stage1_data["model2_wave_fe"]
    m3 = stage1_data["model3_no_prob_o"]
    diag = stage1_data["vif_and_suppressor_diagnostics"]
    arch_meta = stage1_data["male_archetype_discovery"]
    exp1 = stage2_data["exp1"]
    exp2 = stage2_data["exp2"]
    sweeps = sensitivity_data["population_prior_sweeps"]
    lhs = sensitivity_data["lhs_500_audit"]

    lines: list[str] = []
    lines.append("# RESULTS OBTAINED — Empirically Calibrated Mate-Selection & Synchronization Study")
    lines.append("")
    lines.append("## Executive Hypothesis Scorecard")
    lines.append("")
    lines.append("| Hypothesis | Description | Verdict | Exact Empirical / Simulation Evidence |")
    lines.append("| :--- | :--- | :--- | :--- |")
    for h_key in ("H1", "H2", "H3"):
        sc = scorecard[h_key]
        lines.append(f"| **{h_key}** | {sc['hypothesis']} | **{sc['verdict']}** | {sc['rationale']} |")
    lines.append("")

    # Dataset Audit
    lines.append("## Archival Dataset & Pre-Processing Integrity Audit")
    lines.append("")
    lines.append(f"- **Detected Local File:** `{audit['csv_path']}`")
    lines.append(f"- **SHA-256 Checksum:** `{audit['sha256']}`")
    lines.append(
        f"- **Raw Shape:** `{audit['raw_rows']:,} rows × {audit['raw_cols']} columns` | "
        f"Unique `iid`: `{audit['unique_iid']}` | Waves: `{audit['unique_waves']}` "
        f"(Archival Match: `{audit['matches_expected_archival_shape']}`)"
    )
    lines.append(
        f"- **Clean Listwise Analytic Sample (`N_clean`):** `{sample['n_clean']:,}` dyads "
        f"(`{sample['pct_retained']:.2f}%` retained) across `{sample['n_participants_clean']}` participant clusters; "
        f"Baseline Partner Acceptance (`dec_o`) = `{100.0 * sample['baseline_acceptance_rate']:.2f}%`."
    )
    lines.append(
        f"- **Gender Coding Audit:** `0 = Female (n={sample['gender_audit']['n_female_participants']})`, "
        f"`1 = Male (n={sample['gender_audit']['n_male_participants']})`, "
        f"Opposite-gender dyad share = `{100.0 * sample['gender_audit']['opposite_gender_dyad_fraction']:.2f}%`."
    )
    aux = audit["additional_raw_files"]
    lines.append(
        f"- **Additional Raw/Key Files Logged:** `{', '.join(aux) if aux else 'None'}`"
    )
    lines.append("")

    # Table R1
    lines.append("## Table R1: Stage 1 Participant-Clustered Logistic Regressions (`dec_o`)")
    lines.append("")
    lines.append(
        "| Predictor | M1 β (SE) | M1 OR [95% CI] | M1 p-value | Linear VIF | M2 (Wave FE) β (p) | M3 (No `prob_o`) β (p) | Suppressor Flag |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    sup_map = {s["predictor"]: s for s in diag["suppressor_audit"]}
    all_terms = ["const", *MODEL1_PREDICTORS]
    for term in all_terms:
        c1 = m1["coefficients"][term]
        c2 = m2["coefficients"][term]
        c3 = m3["coefficients"].get(term)

        vif_entry = diag["vif_linear"].get(term)
        if vif_entry is not None:
            vif_str = f"{vif_entry['vif']:.2f}" + (" *" if vif_entry["flagged_ge_5"] else "")
        elif term == "z_LOO_sq":
            vif_str = f"{diag['vif_full_model1']['z_LOO_sq']:.2f} (quad)"
        else:
            vif_str = "—"

        m3_str = f"{c3['beta']:+.3f} ({_fmt_p(c3['p_value'])})" if c3 is not None else "Excluded"

        sup_info = sup_map.get(term)
        if sup_info and sup_info["significant_partial_suppressor"]:
            sup_str = f"SIG SUPPRESSOR (r_biv={sup_info['pearson_r_bivariate']:+.3f})"
        elif sup_info and sup_info["sign_reversal_detected"]:
            sup_str = f"Sign reversal (ns, r_biv={sup_info['pearson_r_bivariate']:+.3f})"
        else:
            sup_str = "None"

        lines.append(
            f"| `{term}` | {c1['beta']:+.4f} ({c1['se']:.4f}) | "
            f"{c1['odds_ratio']:.3f} [{c1['or_ci_low']:.3f}, {c1['or_ci_high']:.3f}] | "
            f"{_fmt_p(c1['p_value'])} | {vif_str} | "
            f"{c2['beta']:+.3f} ({_fmt_p(c2['p_value'])}) | {m3_str} | {sup_str} |"
        )

    lines.append("")
    lines.append(
        f"- **Model Fit Summary:** "
        f"M1 McFadden Pseudo-$R^2$ = `{m1['mcfadden_pseudo_r2']:.4f}` (LL = `{m1['llf']:.2f}`, AIC = `{m1['aic']:.2f}`); "
        f"M2 (+{m2['n_wave_dummies']} Wave FEs) Pseudo-$R^2$ = `{m2['mcfadden_pseudo_r2']:.4f}` (LL = `{m2['llf']:.2f}`); "
        f"M3 (No `prob_o`) Pseudo-$R^2$ = `{m3['mcfadden_pseudo_r2']:.4f}` (LL = `{m3['llf']:.2f}`)."
    )
    lines.append(
        f"- **Max Linear VIF:** `{diag['max_linear_vif']:.3f}` "
        f"(Predictors with VIF ≥ 5.0: `{diag['flagged_vif_predictors'] or 'None'}`)."
    )
    lines.append(
        f"- **Suppressor Audit:** Sign-reversed predictors vs. positive bivariate correlation: "
        f"`{diag['sign_reversed_predictors'] or 'None'}`; "
        f"Statistically significant partial suppressors ($p < 0.05$): "
        f"`{diag['significant_suppressor_predictors'] or 'None'}`."
    )
    lines.append("")

    # Table R2
    lines.append("## Table R2: Empirical Male 4-Archetype Discovery (Columbia Speed Dating, `gender == 1`)")
    lines.append("")
    lines.append(
        f"*Male Sample Cutoffs:* Median `attr_o` = `{arch_meta['male_median_attr_o']:.3f}`, "
        f"Median `social_sync` = `{arch_meta['male_median_social_sync']:+.3f}`, "
        f"Total Male Initiators Classified = `{arch_meta['sum_classified']} / {arch_meta['n_total_male_initiators']}` (100.0%)."
    )
    lines.append("")
    lines.append(
        "| Archetype | n (% Males) | Mean `attr_o` | Mean Social Sync (z) | Mean Yes Rate (`dec` %) | Empirical Acceptance (`dec_o` % [95% CI]) | Mutual Match % |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for arch in ARCHETYPE_ORDER:
        a = arch_meta["archetypes"][arch]
        lines.append(
            f"| `{arch}` | {a['n']} ({a['pct_of_males']:.1f}%) | {a['mean_attr_o']:.2f} | "
            f"{a['mean_social_sync']:+.3f} | {100.0 * a['mean_yes_rate']:.1f}% | "
            f"**{100.0 * a['mean_acceptance_rate']:.2f}%** [{100.0 * a['ci95_low']:.2f}%, {100.0 * a['ci95_high']:.2f}%] | "
            f"{100.0 * a['mean_match_rate']:.2f}% |"
        )
    lines.append("")
    mwu_32 = arch_meta["mann_whitney_tests"]["Arch3_vs_Arch2"]
    mwu_34 = arch_meta["mann_whitney_tests"]["Arch3_vs_Arch4"]
    lines.append(
        f"- **Mann-Whitney U (`Arch 3` vs `Arch 2`):** $\\Delta = {mwu_32['diff_pct_pts']:+.2f}$ pp, "
        f"$U = {mwu_32['u_stat']:.1f}$, two-sided $p = {_fmt_p(mwu_32['p_two_sided'])}$ "
        f"(Holm $p = {_fmt_p(mwu_32['p_holm'])}$), Cliff's $\\delta = {mwu_32['cliffs_delta']:+.3f}$."
    )
    lines.append(
        f"- **Mann-Whitney U (`Arch 3` vs `Arch 4`):** $\\Delta = {mwu_34['diff_pct_pts']:+.2f}$ pp, "
        f"$U = {mwu_34['u_stat']:.1f}$, two-sided $p = {_fmt_p(mwu_34['p_two_sided'])}$ "
        f"(Holm $p = {_fmt_p(mwu_34['p_holm'])}$), Cliff's $\\delta = {mwu_34['cliffs_delta']:+.3f}$."
    )
    lines.append("")

    # Table R3
    lines.append("## Table R3: Stage 2 Experiment 1 — 24-Month Survival & Attachment Breakdown (`240,000` Dyads)")
    lines.append("")
    lines.append(
        "| Regime | M0 Gate Entry % | M3 Survival % | M12 Survival % | M24 Survival % [95% CI] | Cond. M24 Given M0 % | Secure M24 % | Dismissing M24 % | Anxious M24 % | Fearful M24 % |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for reg in EXP1_ALL_REGIMES:
        r = exp1["regimes"][reg]
        att = r["attachment_M24"]
        lines.append(
            f"| **{reg}** | {100.0 * r['M0']['mean']:.2f}% | {100.0 * r['M3']['mean']:.2f}% | "
            f"{100.0 * r['M12']['mean']:.2f}% | "
            f"**{100.0 * r['M24']['mean']:.2f}%** [{100.0 * r['M24']['ci95_low']:.2f}%, {100.0 * r['M24']['ci95_high']:.2f}%] | "
            f"{100.0 * r['conditional_M24_given_M0']['mean']:.2f}% | "
            f"{100.0 * att['Secure']['mean']:.2f}% | {100.0 * att['Dismissing']['mean']:.2f}% | "
            f"{100.0 * att['Anxious']['mean']:.2f}% | {100.0 * att['Fearful']['mean']:.2f}% |"
        )
    lines.append("")
    for comp in exp1["h2_tests"]:
        lines.append(
            f"- **H2 Contrast (`{comp['label_x']}` vs `{comp['label_y']}`):** "
            f"$\\Delta_{{M24}} = {comp['diff_pct_pts']:+.2f}$ pp, $U = {comp['u_stat']:.1f}$, "
            f"raw $p = {_fmt_p(comp['p_raw'])}$, Holm $p = {_fmt_p(comp['p_holm_all3'])}$, "
            f"Cliff's $\\delta = {comp['cliffs_delta']:+.3f}$."
        )
    p3_chk = exp1["anxious_m3_passion_check"]
    p3_mwu = p3_chk["seed_level_mann_whitney"]
    lines.append(
        f"- **Month-3 Active Anxious-Preoccupied Passion Check (`IR` vs `Perfect`):** "
        f"`IR` Mean $P_3 = {p3_chk['IR_pooled_mean_P3']:.4f}$ (`n={p3_chk['IR_active_entering_m3_dyads']}` active entering M3; "
        f"`{p3_chk['IR_active_post_m3_dyads']}` surviving end-of-M3 conflict gate) vs. "
        f"`Perfect` Mean $P_3 = {p3_chk['Perfect_pooled_mean_P3']:.4f}$ (`n={p3_chk['Perfect_active_entering_m3_dyads']}` active entering M3; "
        f"`{p3_chk['Perfect_active_post_m3_dyads']}` surviving end-of-M3 gate); "
        f"seed-level MWU $U = {p3_mwu['u_stat']:.1f}$, $p = {_fmt_p(p3_mwu['p_raw'])}$, Cliff's $\\delta = {p3_mwu['cliffs_delta']:+.3f}$."
    )
    lines.append("")

    # Table R4
    lines.append("## Table R4: Stage 2 Experiment 2 — Full `3 × 3 × 4` Factorial Crossover Matrix (`540,000` Dyads)")
    lines.append("")
    lines.append(
        "| Attractiveness Tier (`z_attr`) | Regime | `t_pre = 0` M24 % [95% CI] | `t_pre = 3` M24 % [95% CI] | `t_pre = 6` M24 % [95% CI] | `t_pre = 9` M24 % [95% CI] |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    lookup = exp2["cell_lookup"]
    for tier in ("Sub-5", "Average", "Top-Decile"):
        z_v = lookup[f"{tier}__Perfect__t0"]["z_attr"]
        for reg in ("Hypo", "Perfect", "Hyper"):
            cells_t = [lookup[f"{tier}__{reg}__t{t}"]["M24"] for t in (0, 3, 6, 9)]
            cell_strs = [
                f"{100.0 * c['mean']:.2f}% [{100.0 * c['ci95_low']:.2f}%, {100.0 * c['ci95_high']:.2f}%]"
                for c in cells_t
            ]
            lines.append(
                f"| **{tier}** (`{z_v:+.1f}`) | `{reg}` | {cell_strs[0]} | {cell_strs[1]} | {cell_strs[2]} | {cell_strs[3]} |"
            )
    lines.append("")
    lines.append("### H3 Crossover Hypothesis Tests Across `t_pre = 0, 3, 6, 9`")
    lines.append("")
    lines.append(
        "| `t_pre` (Months) | Contrast | `Sub-5 + Perfect` M24 % | Comparator M24 % | Δ M24 (pp) | MWU U | Raw p | Holm p (8-Grid) | Focal t=9 Holm p | Cliff's δ |"
    )
    lines.append("| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for c in exp2["crossover_tests_all_tpre"]:
        p_t9_str = _fmt_p(c["p_holm_t9"]) if "p_holm_t9" in c else "—"
        lines.append(
            f"| `{c['t_pre']}` | `Sub-5+Perfect` vs `{c['comparator']}` | "
            f"{100.0 * c['mean_x']:.2f}% | {100.0 * c['mean_y']:.2f}% | "
            f"**{c['diff_pct_pts']:+.2f}** | {c['u_stat']:.1f} | {_fmt_p(c['p_raw'])} | "
            f"{_fmt_p(c['p_holm_grid8'])} | {p_t9_str} | {c['cliffs_delta']:+.3f} |"
        )
    lines.append("")

    # Table R5
    lines.append("## Table R5: Anti-Circularity Sensitivity Sweeps & 500-Draw ±30% Latin Hypercube Audit")
    lines.append("")
    lines.append("### 5A. Cultural & Demographic Attachment Prior Sweeps")
    lines.append("")
    lines.append(
        "| Population Prior | Exp1 `Perfect` M24 % | Exp1 `Hypo` M24 % | Exp1 `Hyper` M24 % | Exp2 (`t_pre=9`) `Sub-5+Perf` % | Exp2 (`t_pre=9`) `Top+Hypo` % | Exp2 (`t_pre=9`) `Top+Hyper` % | H2 & H3 Holm p < 0.05? |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    # Include NCS Baseline row for direct visual comparison
    ncs_h2_pass = all(t["p_holm_all3"] < 0.05 and t["diff"] > 0 for t in exp1["h2_tests"][:2])
    ncs_h3_pass = all(t["p_holm_t9"] < 0.05 and t["diff"] > 0 for t in exp2["h3_focal_t9_tests"])
    lines.append(
        f"| `NCS_Baseline` (58/22/14/6) | {100.0 * exp1['regimes']['Perfect']['M24']['mean']:.2f}% | "
        f"{100.0 * exp1['regimes']['Hypo']['M24']['mean']:.2f}% | "
        f"{100.0 * exp1['regimes']['Hyper']['M24']['mean']:.2f}% | "
        f"{100.0 * lookup['Sub-5__Perfect__t9']['M24']['mean']:.2f}% | "
        f"{100.0 * lookup['Top-Decile__Hypo__t9']['M24']['mean']:.2f}% | "
        f"{100.0 * lookup['Top-Decile__Hyper__t9']['M24']['mean']:.2f}% | "
        f"H2={ncs_h2_pass}, H3={ncs_h3_pass} |"
    )
    for p_name, p_obj in sweeps.items():
        h2_ok = all(t["p_holm_all3"] < 0.05 and t["diff"] > 0 for t in p_obj["exp1_h2_tests"][:2])
        h3_ok = all(t["p_holm_t9"] < 0.05 and t["diff"] > 0 for t in p_obj["exp2_h3_t9_tests"])
        lines.append(
            f"| `{p_name}` | {100.0 * p_obj['exp1_M24']['Perfect']['mean']:.2f}% | "
            f"{100.0 * p_obj['exp1_M24']['Hypo']['mean']:.2f}% | "
            f"{100.0 * p_obj['exp1_M24']['Hyper']['mean']:.2f}% | "
            f"{100.0 * p_obj['exp2_t9_cells']['Sub-5_Perfect']['mean']:.2f}% | "
            f"{100.0 * p_obj['exp2_t9_cells']['Top-Decile_Hypo']['mean']:.2f}% | "
            f"{100.0 * p_obj['exp2_t9_cells']['Top-Decile_Hyper']['mean']:.2f}% | "
            f"H2={h2_ok}, H3={h3_ok} |"
        )
    lines.append("")

    lines.append("### 5B. 500-Draw ±30% 5D Latin Hypercube Perturbation (`[0.70, 1.30]` Simultaneous Scaling)")
    lines.append("")
    lines.append(
        "| Contrast (`Δ_M24`) | Median (pp) | IQR (pp) | Min (pp) | Max (pp) | % Draws > 0 | ≥ 90% Threshold Verdict |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for c_key, c_obj in lhs["contrasts"].items():
        verdict_c = "PASS" if c_obj["passes_90pct_threshold"] else "FAIL (<90%)"
        lines.append(
            f"| `{c_key}` | {100.0 * c_obj['median']:+.2f} | {100.0 * c_obj['iqr']:.2f} | "
            f"{100.0 * c_obj['min']:+.2f} | {100.0 * c_obj['max']:+.2f} | "
            f"**{c_obj['pct_positive']:.1f}%** | **{verdict_c}** |"
        )
    jp = lhs["joint_pass_rates"]
    lines.append("")
    lines.append(
        f"- **Joint H2 Robustness Pass Rate (`Perfect > Hypo` & `Perfect > Hyper`):** "
        f"`{jp['H2_joint_pass_pct']:.2f}%` ({'PASS' if jp['H2_passes_threshold'] else 'FAIL'} vs. 90.0% pre-registered criterion)."
    )
    lines.append(
        f"- **Joint H3 Robustness Pass Rate (`Sub-5+Perfect > Top-Decile+Hypo` & `> Top-Decile+Hyper` at `t_pre=9`):** "
        f"`{jp['H3_joint_pass_pct']:.2f}%` ({'PASS' if jp['H3_passes_threshold'] else 'FAIL'} vs. 90.0% pre-registered criterion)."
    )
    lines.append("")

    # Ready-to-paste abstract snippet
    lines.append("## Ready-to-Paste Abstract Snippet (`[PENDING EMPIRICAL RUN]` Replacement)")
    lines.append("")
    lines.append(f"> {abstract_snippet}")
    lines.append("")

    # Visual gallery
    lines.append("## 300-DPI Matplotlib Publication Figures")
    lines.append("")
    lines.append("### Figure 1 — Stage 1 Empirical Standardized Betas (Model 1 Forest Plot)")
    lines.append("![Figure 1](fig1_empirical_betas.png)")
    lines.append("")
    lines.append("### Figure 1b — Stage 1 Real Columbia Male 4-Archetype Acceptance Rates")
    lines.append("![Figure 1b](fig1b_empirical_archetypes.png)")
    lines.append("")
    lines.append("### Figure 2 — Stage 2 (Exp 1) 24-Month Survival Curves & Month-12 Cliff")
    lines.append("![Figure 2](fig2_24month_survival.png)")
    lines.append("")
    lines.append("### Figure 3 — Stage 2 (Exp 1) Regime × Adult Attachment Month-24 Heatmap")
    lines.append("![Figure 3](fig3_attachment_heatmap.png)")
    lines.append("")
    lines.append("### Figure 4 — Stage 2 (Exp 2) Acquaintance Gate Crossover & Month-24 Survival")
    lines.append("![Figure 4](fig4_sub5_crossover.png)")
    lines.append("")
    lines.append("### Figure 5 — 500-Draw ±30% 5D Latin Hypercube Robustness Distributions")
    lines.append("![Figure 5](fig5_lhs_robustness.png)")
    lines.append("")

    return "\n".join(lines)


def _style_worksheet(ws: openpyxl.worksheet.worksheet.Worksheet) -> None:
    header_fill = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)
    thin_side = Side(border_style="thin", color="D9D9D9")
    border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    ws.freeze_panes = "A2"
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for row in ws.iter_rows(min_row=2, max_row=ws.max_row, max_col=ws.max_column):
        for cell in row:
            cell.border = border
            if isinstance(cell.value, float):
                col_header = str(ws.cell(row=1, column=cell.column).value or "").lower()
                if "pct" in col_header or "rate" in col_header or "survival" in col_header or "m0" in col_header or "m3" in col_header or "m12" in col_header or "m24" in col_header:
                    if abs(cell.value) <= 1.5 and "pp" not in col_header and "pct_pos" not in col_header and "pass_pct" not in col_header:
                        cell.number_format = "0.00%"
                    else:
                        cell.number_format = "0.00"
                elif "p_val" in col_header or "p_raw" in col_header or "p_holm" in col_header or "p_two" in col_header:
                    cell.number_format = "0.0000" if cell.value >= 0.0001 else "0.00E+00"
                else:
                    cell.number_format = "0.0000"

    for col_idx in range(1, ws.max_column + 1):
        col_letter = get_column_letter(col_idx)
        max_len = 10
        for row_idx in range(1, min(ws.max_row + 1, 200)):
            val = ws.cell(row=row_idx, column=col_idx).value
            if val is not None:
                max_len = max(max_len, min(len(str(val)) + 3, 52))
        ws.column_dimensions[col_letter].width = max_len


def export_excel_workbook(
    stage1_data: dict[str, Any],
    stage2_data: dict[str, Any],
    sensitivity_data: dict[str, Any],
    lhs_df: pd.DataFrame,
    scorecard: dict[str, dict[str, Any]],
    abstract_snippet: str,
    out_xlsx: Path,
) -> None:
    """Create multi-tab `RESULTS_OBTAINED.xlsx` workbook."""
    wb = openpyxl.Workbook()
    # 1. Scorecard
    ws_sc = wb.active
    ws_sc.title = "Scorecard"
    ws_sc.append(["Hypothesis", "Description", "Verdict", "Evidence_Summary"])
    for h_k in ("H1", "H2", "H3"):
        ws_sc.append([h_k, scorecard[h_k]["hypothesis"], scorecard[h_k]["verdict"], scorecard[h_k]["rationale"]])
    ws_sc.append(["Abstract_Snippet", "Ready-to-paste summary", "COMPLETE", abstract_snippet])
    _style_worksheet(ws_sc)

    # 2. Stage1_Logit
    ws_lgt = wb.create_sheet("Stage1_Logit")
    ws_lgt.append(
        [
            "Predictor",
            "M1_Beta",
            "M1_SE",
            "M1_Z",
            "M1_p_value",
            "M1_Odds_Ratio",
            "M1_CI95_Low",
            "M1_CI95_High",
            "Linear_VIF",
            "M2_WaveFE_Beta",
            "M2_WaveFE_p_value",
            "M3_NoProb_Beta",
            "M3_NoProb_p_value",
        ]
    )
    m1_c = stage1_data["model1_primary"]["coefficients"]
    m2_c = stage1_data["model2_wave_fe"]["coefficients"]
    m3_c = stage1_data["model3_no_prob_o"]["coefficients"]
    vif_lin = stage1_data["vif_and_suppressor_diagnostics"]["vif_linear"]
    for term in ["const", *MODEL1_PREDICTORS]:
        c1 = m1_c[term]
        c2 = m2_c[term]
        c3 = m3_c.get(term)
        vif_v = vif_lin[term]["vif"] if term in vif_lin else None
        ws_lgt.append(
            [
                term,
                c1["beta"],
                c1["se"],
                c1["z_stat"],
                c1["p_value"],
                c1["odds_ratio"],
                c1["ci_low"],
                c1["ci_high"],
                vif_v,
                c2["beta"],
                c2["p_value"],
                c3["beta"] if c3 else None,
                c3["p_value"] if c3 else None,
            ]
        )
    _style_worksheet(ws_lgt)

    # 3. Stage1_Archetypes
    ws_arch = wb.create_sheet("Stage1_Archetypes")
    ws_arch.append(
        [
            "Archetype",
            "N_Males",
            "Pct_of_Males_pp",
            "Mean_Attr_o",
            "Mean_Social_Sync_z",
            "Mean_Yes_Rate",
            "Mean_Acceptance_Rate",
            "CI95_Low_Rate",
            "CI95_High_Rate",
            "Mean_Match_Rate",
        ]
    )
    archs = stage1_data["male_archetype_discovery"]["archetypes"]
    for arch in ARCHETYPE_ORDER:
        a = archs[arch]
        ws_arch.append(
            [
                arch,
                a["n"],
                a["pct_of_males"],
                a["mean_attr_o"],
                a["mean_social_sync"],
                a["mean_yes_rate"],
                a["mean_acceptance_rate"],
                a["ci95_low"],
                a["ci95_high"],
                a["mean_match_rate"],
            ]
        )
    _style_worksheet(ws_arch)

    # 4. Stage2_Exp1
    ws_e1 = wb.create_sheet("Stage2_Exp1")
    ws_e1.append(
        [
            "Regime",
            "M0_Survival",
            "M3_Survival",
            "M6_Survival",
            "M12_Survival",
            "M24_Survival",
            "M24_CI95_Low",
            "M24_CI95_High",
            "Cond_M24_Given_M0_Rate",
            "Secure_M24_Survival",
            "Dismissing_M24_Survival",
            "Anxious_M24_Survival",
            "Fearful_M24_Survival",
        ]
    )
    for reg in EXP1_ALL_REGIMES:
        r = stage2_data["exp1"]["regimes"][reg]
        att = r["attachment_M24"]
        ws_e1.append(
            [
                reg,
                r["M0"]["mean"],
                r["M3"]["mean"],
                r["M6"]["mean"],
                r["M12"]["mean"],
                r["M24"]["mean"],
                r["M24"]["ci95_low"],
                r["M24"]["ci95_high"],
                r["conditional_M24_given_M0"]["mean"],
                att["Secure"]["mean"],
                att["Dismissing"]["mean"],
                att["Anxious"]["mean"],
                att["Fearful"]["mean"],
            ]
        )
    _style_worksheet(ws_e1)

    # 5. Stage2_Exp2_Crossover
    ws_e2 = wb.create_sheet("Stage2_Exp2_Crossover")
    ws_e2.append(
        [
            "Attr_Tier",
            "z_attr",
            "Regime",
            "t_pre_Months",
            "M0_Survival",
            "M12_Survival",
            "M24_Survival",
            "M24_SD",
            "M24_CI95_Low",
            "M24_CI95_High",
        ]
    )
    for rec in stage2_data["exp2"]["cells"]:
        ws_e2.append(
            [
                rec["attr_tier"],
                rec["z_attr"],
                rec["regime"],
                rec["t_pre"],
                rec["M0"]["mean"],
                rec["M12"]["mean"],
                rec["M24"]["mean"],
                rec["M24"]["sd"],
                rec["M24"]["ci95_low"],
                rec["M24"]["ci95_high"],
            ]
        )
    _style_worksheet(ws_e2)

    # 6. LHS_500_Draws
    ws_lhs = wb.create_sheet("LHS_500_Draws")
    ws_lhs.append(list(lhs_df.columns))
    for row_vals in lhs_df.itertuples(index=False, name=None):
        ws_lhs.append(list(row_vals))
    _style_worksheet(ws_lhs)

    wb.save(out_xlsx)


def export_all_results(
    stage1_data: dict[str, Any],
    stage2_data: dict[str, Any],
    sensitivity_data: dict[str, Any],
    lhs_df: pd.DataFrame,
    figure_paths: list[Path],
    outputs_dir: Path = OUTPUTS_DIR,
) -> dict[str, Path]:
    """Generate `RESULTS_OBTAINED.md`, `RESULTS_OBTAINED.xlsx`, and `results_all.json`."""
    outputs_dir.mkdir(parents=True, exist_ok=True)

    scorecard = evaluate_hypothesis_scorecard(stage1_data, stage2_data, sensitivity_data)
    abstract_snippet = _build_abstract_snippet(
        stage1_data, stage2_data, sensitivity_data, scorecard
    )

    md_text = build_markdown_report(
        stage1_data=stage1_data,
        stage2_data=stage2_data,
        sensitivity_data=sensitivity_data,
        scorecard=scorecard,
        abstract_snippet=abstract_snippet,
    )
    md_path = outputs_dir / "RESULTS_OBTAINED.md"
    md_path.write_text(md_text, encoding="utf-8")

    xlsx_path = outputs_dir / "RESULTS_OBTAINED.xlsx"
    export_excel_workbook(
        stage1_data=stage1_data,
        stage2_data=stage2_data,
        sensitivity_data=sensitivity_data,
        lhs_df=lhs_df,
        scorecard=scorecard,
        abstract_snippet=abstract_snippet,
        out_xlsx=xlsx_path,
    )

    all_payload = {
        "hypothesis_scorecard": scorecard,
        "abstract_snippet": abstract_snippet,
        "stage1_path_a": stage1_data,
        "stage2_path_b": stage2_data,
        "sensitivity_and_lhs": sensitivity_data,
        "generated_figures": [sanitize_repo_path(p) for p in figure_paths],
    }
    json_path = outputs_dir / "results_all.json"
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(all_payload, fh, indent=2, allow_nan=False)

    return {
        "markdown": md_path,
        "excel": xlsx_path,
        "json": json_path,
    }
