"""Single CLI Entrypoint (`run_all.py`) Executing Full Hybrid Path A + Path B Pipeline."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.bridge_entry_gate import CalibratedBridgeParams
from src.config import OUTPUTS_DIR
from src.data_loader import discover_speed_dating_csv
from src.path_a_calibration import run_path_a_calibration
from src.path_b_simulation import run_path_b_simulations
from src.pdf_report_generator import generate_pdf_report
from src.plotting import generate_all_figures
from src.results_exporter import export_all_results
from src.sensitivity_lhs import run_full_sensitivity_suite


def _assert_no_nan_or_inf_in_obj(obj: Any, path: str = "root") -> None:
    """Recursively verify zero NaN/Inf floats across nested dicts/lists."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise AssertionError(f"NaN/Inf detected at JSON path `{path}`: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_or_inf_in_obj(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_no_nan_or_inf_in_obj(v, f"{path}[{idx}]")


def audit_outputs_directory(outputs_dir: Path) -> None:
    """Post-run integrity audit verifying zero NaN/Inf, exact dyad counts, and 6 300-DPI PNGs."""
    results_json = outputs_dir / "results_all.json"
    if not results_json.exists():
        raise FileNotFoundError(f"Missing `{results_json}`")

    with results_json.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    _assert_no_nan_or_inf_in_obj(payload)

    exp1_total = payload["stage2_path_b"]["exp1"]["total_dyads"]
    exp1_prim = payload["stage2_path_b"]["exp1"]["primary_dyads_total"]
    exp1_ir = payload["stage2_path_b"]["exp1"]["ir_dyads_total"]
    exp2_total = payload["stage2_path_b"]["exp2"]["total_dyads"]

    if exp1_prim != 180_000 or exp1_ir != 60_000 or exp1_total != 240_000:
        raise AssertionError(
            f"Exp 1 dyad count mismatch: primary={exp1_prim}, ir={exp1_ir}, total={exp1_total}"
        )
    if exp2_total != 540_000:
        raise AssertionError(f"Exp 2 dyad count mismatch: total={exp2_total}")

    for csv_file in sorted(outputs_dir.glob("*.csv")):
        df_c = pd.read_csv(csv_file)
        num_cols = df_c.select_dtypes(include=[np.number]).columns
        if len(num_cols) > 0:
            arr = df_c[num_cols].to_numpy(dtype=float)
            if not np.all(np.isfinite(arr)):
                raise AssertionError(f"Non-finite values detected in `{csv_file}`")

    expected_pngs = [
        "fig1_empirical_betas.png",
        "fig1b_empirical_archetypes.png",
        "fig2_24month_survival.png",
        "fig3_attachment_heatmap.png",
        "fig4_sub5_crossover.png",
        "fig5_lhs_robustness.png",
    ]
    for png_name in expected_pngs:
        p = outputs_dir / png_name
        if not p.exists() or p.stat().st_size < 10_000:
            raise AssertionError(f"Figure `{p}` missing or unexpectedly empty.")


def main() -> int:
    t0 = time.perf_counter()
    print("=" * 78)
    print("EMPIRICALLY CALIBRATED HYBRID PATH A + PATH B SYNCHRONIZATION PIPELINE")
    print("=" * 78)

    try:
        csv_path, aux_files = discover_speed_dating_csv()
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(f"[1/6] Detected Local Raw CSV: {csv_path}")
    if aux_files:
        print(f"      Additional workspace raw/key files ({len(aux_files)}):")
        for af in aux_files:
            print(f"        - {af}")

    print("[2/6] Running Stage 1 (Path A) Empirical Calibration (Clustered Logit + LOO + Archetypes)...")
    stage1_data, audit = run_path_a_calibration(outputs_dir=OUTPUTS_DIR)
    print(
        f"      Raw shape: {audit.raw_rows:,} x {audit.raw_cols} | "
        f"N_clean: {stage1_data['sample_summary']['n_clean']:,} | "
        f"Participants: {stage1_data['sample_summary']['n_participants_clean']} | "
        f"M1 Pseudo-R2: {stage1_data['model1_primary']['mcfadden_pseudo_r2']:.4f}"
    )

    print("[3/6] Loading Calibrated Bridge Gate & Executing Stage 2 ABM (240k Exp 1 + 540k Exp 2)...")
    bridge_params = CalibratedBridgeParams.from_json(OUTPUTS_DIR / "calibrated_params.json")
    stage2_data = run_path_b_simulations(bridge_params=bridge_params, outputs_dir=OUTPUTS_DIR)
    print(
        f"      Exp 1 Total Dyads: {stage2_data['exp1']['total_dyads']:,} | "
        f"Exp 2 Total Dyads: {stage2_data['exp2']['total_dyads']:,}"
    )

    print("[4/6] Running Anti-Circularity Sensitivity Sweeps & 500-Draw ±30% LHS Audit...")
    sensitivity_data, lhs_df = run_full_sensitivity_suite(
        bridge_params=bridge_params,
        outputs_dir=OUTPUTS_DIR,
    )
    jp = sensitivity_data["lhs_500_audit"]["joint_pass_rates"]
    print(
        f"      LHS Joint Pass Rates -> H2: {jp['H2_joint_pass_pct']:.1f}% | "
        f"H3: {jp['H3_joint_pass_pct']:.1f}%"
    )

    print("[5/6] Rendering 6 Publication-Ready 300-DPI Figures...")
    fig_paths = generate_all_figures(
        stage1_data=stage1_data,
        stage2_data=stage2_data,
        sensitivity_data=sensitivity_data,
        lhs_df=lhs_df,
        outputs_dir=OUTPUTS_DIR,
    )
    for fp in fig_paths:
        print(f"      Saved: {fp}")

    print("[6/6] Exporting RESULTS_OBTAINED.md, RESULTS_OBTAINED.xlsx, and results_all.json...")
    exported = export_all_results(
        stage1_data=stage1_data,
        stage2_data=stage2_data,
        sensitivity_data=sensitivity_data,
        lhs_df=lhs_df,
        figure_paths=fig_paths,
        outputs_dir=OUTPUTS_DIR,
    )
    pdf_path = generate_pdf_report(
        results_json_path=exported["json"],
        outputs_dir=OUTPUTS_DIR,
        also_copy_to_root=True,
    )
    audit_outputs_directory(OUTPUTS_DIR)

    elapsed = time.perf_counter() - t0
    print("=" * 78)
    print(f"PIPELINE COMPLETED & VERIFIED IN {elapsed:.2f}s")
    print(f"  Markdown Report : {exported['markdown']}")
    print(f"  Excel Workbook  : {exported['excel']}")
    print(f"  PDF Report      : {pdf_path}")
    print(f"  Master JSON     : {exported['json']}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
