"""Stage 1 (Path A): Empirical Calibration on Columbia Speed Dating Data.

Implements:
  - Zero-leakage Leave-One-Out (`LOO`) unselective liking rate prior to covariate deletion
  - Z-score standardization & quadratic selectivity curvature (`z_LOO_sq`)
  - Participant-clustered Liang-Zeger Logistic Regression (Models 1, 2, 3)
  - Variance Inflation Factor (VIF) & Partial Suppressor Diagnostics
  - Empirical Male 4-Archetype Discovery & Mann-Whitney U Tests
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.config import (
    ARCHETYPE_ORDER,
    ARCHETYPE_YES_MAX,
    ARCHETYPE_YES_MIN,
    CONTINUOUS_PREDICTORS,
    MODEL1_PREDICTORS,
    MODEL3_PREDICTORS,
    OUTPUTS_DIR,
    PARTNER_RATING_COLS,
    PROJECT_ROOT,
    REQUIRED_COLUMNS,
    VIF_FLAG_THRESHOLD,
    VIF_LINEAR_PREDICTORS,
)
from src.data_loader import DatasetAudit, load_speed_dating_data


def sanitize_repo_path(path_like: Path | str) -> str:
    """Convert local filesystem paths to portable repo-relative POSIX paths (zero local path leakage)."""
    p = Path(path_like).resolve()
    try:
        return p.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return p.name


def compute_cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Cliff's delta non-parametric dominance effect size in [-1, 1]."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.size == 0 or y_arr.size == 0:
        return 0.0
    diff = x_arr[:, None] - y_arr[None, :]
    gt = int(np.sum(diff > 0.0))
    lt = int(np.sum(diff < 0.0))
    return float((gt - lt) / (x_arr.size * y_arr.size))


def compute_loo_selectivity(df: pd.DataFrame) -> pd.Series:
    """Compute zero-leakage Leave-One-Out liking rate `LOO_{i,-k}` per initiator `iid`.

    Formula (computed BEFORE listwise covariate deletion, requiring n_i >= 2 valid dates):
        LOO_{i,-k} = (sum_{j != k} dec_{ij}) / (n_i - 1)

    Guarantees that row k's own `dec` never enters `LOO` on row k.
    """
    iid = pd.to_numeric(df["iid"], errors="coerce")
    dec = pd.to_numeric(df["dec"], errors="coerce")

    temp = pd.DataFrame({"iid": iid, "dec": dec}, index=df.index)
    valid_iid_mask = temp["iid"].notna()

    loo = pd.Series(np.nan, index=df.index, dtype=float)
    if not valid_iid_mask.any():
        return loo

    # Group strictly by initiator iid to ensure exact row-k exclusion without float drift
    for _, grp in temp.loc[valid_iid_mask].groupby("iid", sort=False):
        dec_vals = grp["dec"].to_numpy(dtype=float)
        valid_dec = ~np.isnan(dec_vals)
        n_valid = int(np.sum(valid_dec))
        if n_valid < 2:
            continue

        # Exact leave-one-out sum over j != k for each position k in this participant's dates
        m = len(dec_vals)
        loo_grp = np.full(m, np.nan, dtype=float)
        for k in range(m):
            mask_other = valid_dec.copy()
            mask_other[k] = False
            denom = int(np.sum(mask_other))
            if denom >= 1:
                loo_grp[k] = float(np.sum(dec_vals[mask_other]) / denom)

        loo.loc[grp.index] = loo_grp

    return loo


def verify_gender_coding(df: pd.DataFrame) -> dict[str, Any]:
    """Programmatically verify Columbia codebook gender coding (`0 = Female, 1 = Male`)."""
    gender_s = pd.to_numeric(df["gender"], errors="coerce")
    iid_s = pd.to_numeric(df["iid"], errors="coerce")
    pid_s = pd.to_numeric(df["pid"], errors="coerce")

    unique_codes = sorted(int(v) for v in gender_s.dropna().unique())
    if set(unique_codes) != {0, 1}:
        raise ValueError(f"Unexpected gender codes in dataset: {unique_codes}; expected {{0, 1}}.")

    iid_gender_map = (
        pd.DataFrame({"iid": iid_s, "gender": gender_s})
        .dropna()
        .drop_duplicates(subset=["iid"])
        .set_index("iid")["gender"]
    )
    n_female_iids = int((iid_gender_map == 0).sum())
    n_male_iids = int((iid_gender_map == 1).sum())

    partner_gender = pid_s.map(iid_gender_map)
    valid_pair = gender_s.notna() & partner_gender.notna()
    opposite_sex_share = (
        float((gender_s[valid_pair] != partner_gender[valid_pair]).mean())
        if valid_pair.any()
        else 0.0
    )

    return {
        "coding": {"0": "Female", "1": "Male"},
        "unique_codes": unique_codes,
        "n_female_participants": n_female_iids,
        "n_male_participants": n_male_iids,
        "n_total_participants": int(len(iid_gender_map)),
        "opposite_gender_dyad_fraction": opposite_sex_share,
    }


def prepare_path_a_sample(
    raw_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, float]], dict[str, Any]]:
    """Extract required columns, compute pre-deletion LOO, listwise clean, and z-score."""
    work_df = pd.DataFrame(index=raw_df.index)
    for col in REQUIRED_COLUMNS:
        work_df[col] = pd.to_numeric(raw_df[col], errors="coerce")

    gender_audit = verify_gender_coding(work_df)

    # Step 1: Compute LOO BEFORE listwise deletion of partner covariates
    work_df["LOO"] = compute_loo_selectivity(work_df)

    # Step 2: Listwise deletion on model variables
    listwise_cols = ["iid", "wave", "dec_o", "gender", "LOO", *PARTNER_RATING_COLS]
    model_df = work_df.dropna(subset=listwise_cols).copy()
    model_df["iid"] = model_df["iid"].astype(int)
    model_df["wave"] = model_df["wave"].astype(int)
    model_df["dec_o"] = model_df["dec_o"].astype(int)
    model_df["gender"] = model_df["gender"].astype(float)

    # Step 3: Z-score standardize all 8 continuous predictors (mean=0, std=1)
    scaler_stats: dict[str, dict[str, float]] = {}
    for col in CONTINUOUS_PREDICTORS:
        mu = float(model_df[col].mean())
        sd = float(model_df[col].std(ddof=1))
        if sd <= 0.0 or np.isnan(sd):
            raise ValueError(f"Degenerate standard deviation for `{col}`: {sd}")
        scaler_stats[col] = {"mean": mu, "std": sd}
        model_df[f"z_{col}"] = (model_df[col] - mu) / sd

    model_df["z_LOO_sq"] = model_df["z_LOO"] ** 2

    sample_meta = {
        "n_raw": int(len(work_df)),
        "n_clean": int(len(model_df)),
        "n_dropped_listwise": int(len(work_df) - len(model_df)),
        "pct_retained": float(100.0 * len(model_df) / max(len(work_df), 1)),
        "n_participants_raw": int(work_df["iid"].dropna().nunique()),
        "n_participants_clean": int(model_df["iid"].nunique()),
        "n_waves_raw": int(work_df["wave"].dropna().nunique()),
        "n_waves_clean": int(model_df["wave"].nunique()),
        "baseline_acceptance_rate": float(model_df["dec_o"].mean()),
        "baseline_yes_rate_dec": float(model_df["dec"].dropna().mean()),
        "gender_audit": gender_audit,
    }
    return work_df, model_df, scaler_stats, sample_meta


def _fit_clustered_logit(
    y: pd.Series,
    X: pd.DataFrame,
    groups: pd.Series,
    export_terms: list[str] | None = None,
) -> dict[str, Any]:
    """Fit logistic regression with participant-clustered Liang-Zeger standard errors."""
    logit_mod = sm.Logit(y, X)
    try:
        res = logit_mod.fit(
            cov_type="cluster",
            cov_kwds={"groups": groups},
            disp=False,
            maxiter=250,
        )
    except np.linalg.LinAlgError:
        res = logit_mod.fit(
            method="bfgs",
            cov_type="cluster",
            cov_kwds={"groups": groups},
            disp=False,
            maxiter=500,
        )

    conf = res.conf_int(alpha=0.05)
    terms_to_export = export_terms if export_terms is not None else list(X.columns)

    coef_table: dict[str, dict[str, float]] = {}
    for term in terms_to_export:
        beta = float(res.params[term])
        se = float(res.bse[term])
        z_stat = float(res.tvalues[term])
        p_val = float(res.pvalues[term])
        ci_low = float(conf.loc[term, 0])
        ci_high = float(conf.loc[term, 1])
        coef_table[term] = {
            "beta": beta,
            "se": se,
            "z_stat": z_stat,
            "p_value": p_val,
            "odds_ratio": float(np.exp(min(beta, 50.0))),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "or_ci_low": float(np.exp(min(ci_low, 50.0))),
            "or_ci_high": float(np.exp(min(ci_high, 50.0))),
        }

    return {
        "coefficients": coef_table,
        "n_clean": int(res.nobs),
        "n_participants": int(groups.nunique()),
        "llf": float(res.llf),
        "llnull": float(res.llnull),
        "mcfadden_pseudo_r2": float(res.prsquared),
        "aic": float(res.aic),
        "bic": float(res.bic),
        "converged": bool(res.mle_retvals.get("converged", True)),
    }


def compute_vif_and_suppressors(
    model_df: pd.DataFrame,
    model1_coefs: dict[str, dict[str, float]],
) -> dict[str, Any]:
    """Compute linear-predictor VIFs and identify classical/partial suppressor effects."""
    X_lin = sm.add_constant(model_df[list(VIF_LINEAR_PREDICTORS)], has_constant="add")
    X_lin_mat = X_lin.to_numpy(dtype=float)

    vif_linear: dict[str, dict[str, float | bool]] = {}
    for idx, col in enumerate(X_lin.columns):
        if col == "const":
            continue
        val = float(variance_inflation_factor(X_lin_mat, idx))
        vif_linear[col] = {
            "vif": val,
            "flagged_ge_5": bool(val >= VIF_FLAG_THRESHOLD),
        }

    X_full = sm.add_constant(model_df[list(MODEL1_PREDICTORS)], has_constant="add")
    X_full_mat = X_full.to_numpy(dtype=float)
    vif_full_model1: dict[str, float] = {}
    for idx, col in enumerate(X_full.columns):
        if col == "const":
            continue
        vif_full_model1[col] = float(variance_inflation_factor(X_full_mat, idx))

    # Bivariate vs. multivariate sign audit for suppressor detection
    suppressor_audit: list[dict[str, Any]] = []
    y = model_df["dec_o"]
    groups = model_df["iid"]

    for raw_col in CONTINUOUS_PREDICTORS:
        z_col = f"z_{raw_col}"
        r_biv, p_corr = stats.pearsonr(model_df[z_col].to_numpy(), y.to_numpy())
        X_biv = sm.add_constant(model_df[[z_col]], has_constant="add")
        biv_fit = _fit_clustered_logit(y, X_biv, groups, export_terms=[z_col])
        beta_biv = biv_fit["coefficients"][z_col]["beta"]
        p_biv = biv_fit["coefficients"][z_col]["p_value"]

        beta_multi = model1_coefs[z_col]["beta"]
        p_multi = model1_coefs[z_col]["p_value"]

        sign_reversal = (beta_biv > 0.0 and p_biv < 0.05 and beta_multi < 0.0) or (
            beta_biv < 0.0 and p_biv < 0.05 and beta_multi > 0.0
        )
        is_sig_suppressor = bool(sign_reversal and p_multi < 0.05)

        suppressor_audit.append(
            {
                "predictor": z_col,
                "pearson_r_bivariate": float(r_biv),
                "pearson_p_bivariate": float(p_corr),
                "bivariate_logit_beta": float(beta_biv),
                "bivariate_logit_p": float(p_biv),
                "model1_multivariate_beta": float(beta_multi),
                "model1_multivariate_p": float(p_multi),
                "sign_reversal_detected": bool(sign_reversal),
                "significant_partial_suppressor": is_sig_suppressor,
            }
        )

    flagged_vifs = [k for k, v in vif_linear.items() if v["flagged_ge_5"]]
    flagged_suppressors = [
        item["predictor"] for item in suppressor_audit if item["sign_reversal_detected"]
    ]
    sig_suppressors = [
        item["predictor"]
        for item in suppressor_audit
        if item["significant_partial_suppressor"]
    ]

    return {
        "vif_linear": vif_linear,
        "vif_full_model1": vif_full_model1,
        "max_linear_vif": float(max(v["vif"] for v in vif_linear.values())),  # type: ignore[arg-type]
        "flagged_vif_predictors": flagged_vifs,
        "suppressor_audit": suppressor_audit,
        "sign_reversed_predictors": flagged_suppressors,
        "significant_suppressor_predictors": sig_suppressors,
    }


def discover_male_archetypes(
    work_df: pd.DataFrame,
    scaler_stats: dict[str, dict[str, float]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Classify 100% of male initiators into the 4 pre-registered archetypes + Other."""
    df_m = work_df.loc[work_df["gender"] == 1.0].copy()
    df_m["iid"] = df_m["iid"].astype(int)

    mu_fun, sd_fun = scaler_stats["fun_o"]["mean"], scaler_stats["fun_o"]["std"]
    mu_shar, sd_shar = scaler_stats["shar_o"]["mean"], scaler_stats["shar_o"]["std"]

    df_m["z_fun_o"] = (df_m["fun_o"] - mu_fun) / sd_fun
    df_m["z_shar_o"] = (df_m["shar_o"] - mu_shar) / sd_shar
    df_m["row_social_sync"] = df_m[["z_fun_o", "z_shar_o"]].mean(axis=1)

    agg = (
        df_m.groupby("iid", as_index=False)
        .agg(
            n_dates=("dec", "count"),
            mean_attr_o=("attr_o", "mean"),
            mean_z_fun_o=("z_fun_o", "mean"),
            mean_z_shar_o=("z_shar_o", "mean"),
            mean_social_sync=("row_social_sync", "mean"),
            overall_yes_rate=("dec", "mean"),
            empirical_acceptance_rate=("dec_o", "mean"),
            empirical_match_rate=("match", "mean"),
        )
        .sort_values("iid")
        .reset_index(drop=True)
    )

    med_attr = float(agg["mean_attr_o"].median())
    med_sync = float(agg["mean_social_sync"].median())

    high_looks = agg["mean_attr_o"] >= med_attr
    sub5_looks = agg["mean_attr_o"] < med_attr
    high_sync = agg["mean_social_sync"] >= med_sync
    low_sync = agg["mean_social_sync"] < med_sync
    opt_yes = (agg["overall_yes_rate"] >= ARCHETYPE_YES_MIN) & (
        agg["overall_yes_rate"] <= ARCHETYPE_YES_MAX
    )
    hyper_yes = agg["overall_yes_rate"] > ARCHETYPE_YES_MAX

    c1 = high_looks & high_sync & opt_yes
    c2 = high_looks & low_sync
    c3 = sub5_looks & high_sync & opt_yes
    c4 = sub5_looks & hyper_yes

    # Verify strict pairwise mutual exclusivity
    overlap_sum = c1.astype(int) + c2.astype(int) + c3.astype(int) + c4.astype(int)
    if int(overlap_sum.max()) > 1:
        raise RuntimeError("Archetype conditions overlapped unexpectedly.")

    labels = np.full(len(agg), "Other_Unclassified", dtype=object)
    labels[c1.to_numpy()] = "Arch1_HighLooks_OptSync"
    labels[c2.to_numpy()] = "Arch2_HighLooks_HypoSync"
    labels[c3.to_numpy()] = "Arch3_Sub5_OptSync"
    labels[c4.to_numpy()] = "Arch4_Sub5_HyperSync"
    agg["archetype"] = labels

    # Summary statistics per archetype
    archetype_summaries: dict[str, dict[str, Any]] = {}
    for arch in ARCHETYPE_ORDER:
        sub = agg.loc[agg["archetype"] == arch]
        n_arch = int(len(sub))
        acc = sub["empirical_acceptance_rate"].to_numpy(dtype=float)
        if n_arch >= 2:
            mean_acc = float(np.mean(acc))
            sd_acc = float(np.std(acc, ddof=1))
            t_crit = float(stats.t.ppf(0.975, df=n_arch - 1))
            hw = t_crit * sd_acc / np.sqrt(n_arch)
            ci_low = float(max(0.0, mean_acc - hw))
            ci_high = float(min(1.0, mean_acc + hw))
        elif n_arch == 1:
            mean_acc = float(acc[0])
            sd_acc = 0.0
            ci_low = mean_acc
            ci_high = mean_acc
        else:
            mean_acc = 0.0
            sd_acc = 0.0
            ci_low = 0.0
            ci_high = 0.0

        archetype_summaries[arch] = {
            "n": n_arch,
            "pct_of_males": float(100.0 * n_arch / max(len(agg), 1)),
            "mean_attr_o": float(sub["mean_attr_o"].mean()) if n_arch > 0 else 0.0,
            "mean_social_sync": float(sub["mean_social_sync"].mean()) if n_arch > 0 else 0.0,
            "mean_yes_rate": float(sub["overall_yes_rate"].mean()) if n_arch > 0 else 0.0,
            "mean_acceptance_rate": mean_acc,
            "sd_acceptance_rate": sd_acc,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
            "mean_match_rate": float(sub["empirical_match_rate"].mean()) if n_arch > 0 else 0.0,
        }

    # Pre-registered Mann-Whitney U tests on `empirical_acceptance_rate`
    acc_arch2 = agg.loc[
        agg["archetype"] == "Arch2_HighLooks_HypoSync", "empirical_acceptance_rate"
    ].to_numpy(dtype=float)
    acc_arch3 = agg.loc[
        agg["archetype"] == "Arch3_Sub5_OptSync", "empirical_acceptance_rate"
    ].to_numpy(dtype=float)
    acc_arch4 = agg.loc[
        agg["archetype"] == "Arch4_Sub5_HyperSync", "empirical_acceptance_rate"
    ].to_numpy(dtype=float)

    def _safe_arch_mwu(
        arr_x: np.ndarray,
        arr_y: np.ndarray,
        comp_name: str,
    ) -> dict[str, Any]:
        mx = float(np.mean(arr_x)) if arr_x.size > 0 else 0.0
        my = float(np.mean(arr_y)) if arr_y.size > 0 else 0.0
        if arr_x.size >= 1 and arr_y.size >= 1:
            u_val, p_val = stats.mannwhitneyu(arr_x, arr_y, alternative="two-sided")
            u_f, p_f = float(u_val), float(p_val)
        else:
            u_f, p_f = 0.0, 1.0
        return {
            "comparison": comp_name,
            "n_arch3": int(arr_x.size),
            "n_comparator": int(arr_y.size),
            "mean_arch3": mx,
            "mean_comparator": my,
            "diff_pct_pts": float(100.0 * (mx - my)),
            "u_stat": u_f,
            "p_two_sided": p_f,
            "cliffs_delta": compute_cliffs_delta(arr_x, arr_y),
        }

    t_3v2 = _safe_arch_mwu(
        acc_arch3, acc_arch2, "Arch3_Sub5_OptSync vs Arch2_HighLooks_HypoSync"
    )
    t_3v4 = _safe_arch_mwu(
        acc_arch3, acc_arch4, "Arch3_Sub5_OptSync vs Arch4_Sub5_HyperSync"
    )
    _, p_holm = multipletests(
        [t_3v2["p_two_sided"], t_3v4["p_two_sided"]], method="holm"
    )[:2]
    t_3v2["p_holm"] = float(p_holm[0])
    t_3v4["p_holm"] = float(p_holm[1])

    tests_summary = {
        "Arch3_vs_Arch2": t_3v2,
        "Arch3_vs_Arch4": t_3v4,
    }

    meta = {
        "n_total_male_initiators": int(len(agg)),
        "sum_classified": int(sum(v["n"] for v in archetype_summaries.values())),
        "male_median_attr_o": med_attr,
        "male_median_social_sync": med_sync,
        "archetypes": archetype_summaries,
        "mann_whitney_tests": tests_summary,
    }
    return agg, meta


def run_path_a_calibration(
    outputs_dir: Path = OUTPUTS_DIR,
    search_roots: list[Path] | None = None,
) -> tuple[dict[str, Any], DatasetAudit]:
    """Execute full Stage 1 (Path A) empirical calibration and save artifacts."""
    outputs_dir.mkdir(parents=True, exist_ok=True)

    raw_df, audit = load_speed_dating_data(search_roots=search_roots)
    work_df, model_df, scaler_stats, sample_meta = prepare_path_a_sample(raw_df)

    y = model_df["dec_o"]
    groups = model_df["iid"]

    # Model 1: Primary Calibration
    X1 = sm.add_constant(model_df[list(MODEL1_PREDICTORS)], has_constant="add")
    focal_terms1 = ["const", *MODEL1_PREDICTORS]
    model1_res = _fit_clustered_logit(y, X1, groups, export_terms=focal_terms1)
    model1_res["baseline_acceptance_rate"] = sample_meta["baseline_acceptance_rate"]

    # VIF & Suppressor Audit
    diagnostics = compute_vif_and_suppressors(model_df, model1_res["coefficients"])

    # Model 2: Wave Fixed-Effects Robustness
    wave_dummies = pd.get_dummies(
        model_df["wave"], prefix="wave", drop_first=True, dtype=float
    )
    X2 = pd.concat([X1, wave_dummies], axis=1)
    model2_res = _fit_clustered_logit(y, X2, groups, export_terms=focal_terms1)
    model2_res["n_wave_dummies"] = int(wave_dummies.shape[1])
    model2_res["baseline_acceptance_rate"] = sample_meta["baseline_acceptance_rate"]

    # Model 3: No-`prob_o` Selectivity Sensitivity
    X3 = sm.add_constant(model_df[list(MODEL3_PREDICTORS)], has_constant="add")
    focal_terms3 = ["const", *MODEL3_PREDICTORS]
    model3_res = _fit_clustered_logit(y, X3, groups, export_terms=focal_terms3)
    model3_res["baseline_acceptance_rate"] = sample_meta["baseline_acceptance_rate"]

    # Empirical Male Archetype Discovery
    archetypes_df, archetypes_meta = discover_male_archetypes(work_df, scaler_stats)
    archetypes_csv_path = outputs_dir / "empirical_archetypes.csv"
    archetypes_df.to_csv(archetypes_csv_path, index=False)

    m1_c = model1_res["coefficients"]
    bridge_betas = {
        "beta_0": m1_c["const"]["beta"],
        "beta_attr": m1_c["z_attr_o"]["beta"],
        "beta_fun": m1_c["z_fun_o"]["beta"],
        "beta_shar": m1_c["z_shar_o"]["beta"],
        "beta_sinc": m1_c["z_sinc_o"]["beta"],
        "beta_intel": m1_c["z_intel_o"]["beta"],
        "beta_amb": m1_c["z_amb_o"]["beta"],
        "beta_prob": m1_c["z_prob_o"]["beta"],
        "beta_LOO": m1_c["z_LOO"]["beta"],
        "beta_LOO2": m1_c["z_LOO_sq"]["beta"],
        "beta_gender": m1_c["gender"]["beta"],
    }

    calibrated_payload: dict[str, Any] = {
        "dataset_audit": {
            "csv_path": sanitize_repo_path(audit.csv_path),
            "sha256": audit.sha256,
            "raw_rows": audit.raw_rows,
            "raw_cols": audit.raw_cols,
            "unique_iid": audit.unique_iid,
            "unique_waves": audit.unique_waves,
            "additional_raw_files": [sanitize_repo_path(af) for af in audit.additional_raw_files],
            "matches_expected_archival_shape": audit.matches_expected_archival_shape,
        },
        "sample_summary": sample_meta,
        "standardization": scaler_stats,
        "bridge_betas": bridge_betas,
        "model1_primary": model1_res,
        "model2_wave_fe": model2_res,
        "model3_no_prob_o": model3_res,
        "vif_and_suppressor_diagnostics": diagnostics,
        "male_archetype_discovery": archetypes_meta,
    }

    calibrated_json_path = outputs_dir / "calibrated_params.json"
    with calibrated_json_path.open("w", encoding="utf-8") as fh:
        json.dump(calibrated_payload, fh, indent=2, allow_nan=False)

    return calibrated_payload, audit
