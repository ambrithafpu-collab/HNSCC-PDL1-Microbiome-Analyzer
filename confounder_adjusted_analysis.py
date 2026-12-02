"""
Confounder-adjusted association models for HNSCC PD-L1 / Fusobacterium data.

This module expects the results dictionary returned by
abundance_analysis.analyse_fusobacterium().

Models:
1. Binary PD-L1 IHC outcome: logistic regression.
2. Continuous PD-L1 CPS, TPS, or mRNA outcome: OLS with HC3 robust
   standard errors.

The user must explicitly specify the covariates present in their clinical
metadata. No covariates are invented or imputed.

Example:
    from abundance_analysis import analyse_fusobacterium
    from confounder_adjusted_analysis import run_adjusted_model

    results = analyse_fusobacterium(microbiome_df, clinical_df)
    adjusted = run_adjusted_model(
        results,
        measurement_type="ihc_status",
        positive_label="Positive",
        continuous_covariates=["age"],
        categorical_covariates=["smoking_status", "tumour_stage"],
    )

Important:
- This is an observational association analysis, not proof of causation.
- Do not fit models with too many predictors for the available sample size.
- Logistic regression may fail or be unstable with separation, sparse groups,
  or small samples. Review warnings and diagnostics.
- The Fusobacterium abundance predictor is log1p-transformed by default.
  This is a modelling scale choice, not a biological absolute-load estimate.
- Relative abundance remains compositional.
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm


ALLOWED_CONTINUOUS_OUTCOMES = {"cps", "tps", "mrna_expression"}


def _prepare_model_frame(
    results: dict,
    measurement_type: str,
    continuous_covariates: list[str],
    categorical_covariates: list[str],
) -> pd.DataFrame:
    if not isinstance(results, dict) or "sample_level" not in results:
        raise ValueError("Pass the results dictionary returned by analyse_fusobacterium().")

    frame = results["sample_level"].copy()
    required = {
        "sample_id",
        "pd_l1_measurement_type",
        "pd_l1_value",
        "fusobacterium_abundance",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"sample_level is missing columns: {sorted(missing)}")

    if len(set(continuous_covariates)) != len(continuous_covariates):
        raise ValueError("Duplicate continuous covariate names were supplied.")
    if len(set(categorical_covariates)) != len(categorical_covariates):
        raise ValueError("Duplicate categorical covariate names were supplied.")
    if set(continuous_covariates) & set(categorical_covariates):
        raise ValueError("A covariate cannot be both continuous and categorical.")

    requested = continuous_covariates + categorical_covariates
    missing_covariates = set(requested) - set(frame.columns)
    if missing_covariates:
        raise ValueError(
            "These covariates are not present in the matched clinical data: "
            f"{sorted(missing_covariates)}"
        )

    frame["pd_l1_measurement_type"] = (
        frame["pd_l1_measurement_type"].astype("string").str.lower()
    )
    frame = frame[frame["pd_l1_measurement_type"] == measurement_type].copy()
    frame["fusobacterium_abundance"] = pd.to_numeric(
        frame["fusobacterium_abundance"], errors="coerce"
    )

    for column in continuous_covariates:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    for column in categorical_covariates:
        frame[column] = frame[column].astype("string").str.strip()
        frame[column] = frame[column].replace("", pd.NA)

    # Complete-case analysis is explicit: no automatic covariate imputation.
    required_for_model = [
        "pd_l1_value",
        "fusobacterium_abundance",
        *continuous_covariates,
        *categorical_covariates,
    ]
    frame = frame.dropna(subset=required_for_model).copy()

    if frame.empty:
        raise ValueError(
            "No complete matched samples remain after selecting the outcome and covariates."
        )
    if (frame["fusobacterium_abundance"] < 0).any():
        raise ValueError("Fusobacterium abundance cannot be negative.")

    return frame


def _build_predictor_matrix(
    frame: pd.DataFrame,
    continuous_covariates: list[str],
    categorical_covariates: list[str],
    log1p_abundance: bool,
) -> tuple[pd.DataFrame, list[str]]:
    abundance = frame["fusobacterium_abundance"].astype(float)
    if log1p_abundance:
        abundance = np.log1p(abundance)

    predictors = pd.DataFrame(
        {"fusobacterium_log1p" if log1p_abundance else "fusobacterium_abundance": abundance},
        index=frame.index,
    )

    for column in continuous_covariates:
        predictors[column] = frame[column].astype(float)

    if categorical_covariates:
        categorical = pd.get_dummies(
            frame[categorical_covariates],
            columns=categorical_covariates,
            drop_first=True,
            dtype=float,
        )
        predictors = pd.concat([predictors, categorical], axis=1)

    predictors = sm.add_constant(predictors, has_constant="add")
    predictors = predictors.astype(float)

    if predictors.isna().any().any():
        raise ValueError("The predictor matrix contains missing values.")
    if np.linalg.matrix_rank(predictors.to_numpy()) < predictors.shape[1]:
        raise ValueError(
            "The predictor matrix is rank-deficient. Check redundant covariates, "
            "constant columns, and sparse categorical levels."
        )

    exposure_name = "fusobacterium_log1p" if log1p_abundance else "fusobacterium_abundance"
    return predictors, [exposure_name]


def _coefficient_table(model, logistic: bool, exposure_terms: list[str]) -> pd.DataFrame:
    confidence = model.conf_int()
    rows = []

    for term in model.params.index:
        estimate = float(model.params[term])
        low = float(confidence.loc[term, 0])
        high = float(confidence.loc[term, 1])

        row = {
            "term": str(term),
            "coefficient": estimate,
            "standard_error": float(model.bse[term]),
            "ci_95_low": low,
            "ci_95_high": high,
            "p_value": float(model.pvalues[term]),
            "is_fusobacterium_term": term in exposure_terms,
        }
        if logistic:
            # Exponentiated coefficients are odds ratios.
            row["odds_ratio"] = float(np.exp(np.clip(estimate, -700, 700)))
            row["odds_ratio_ci_low"] = float(np.exp(np.clip(low, -700, 700)))
            row["odds_ratio_ci_high"] = float(np.exp(np.clip(high, -700, 700)))
        rows.append(row)

    return pd.DataFrame(rows)


def run_adjusted_model(
    results: dict,
    measurement_type: str = "ihc_status",
    positive_label: str | None = None,
    continuous_covariates: list[str] | None = None,
    categorical_covariates: list[str] | None = None,
    log1p_abundance: bool = True,
    minimum_residual_df: int = 5,
) -> dict:
    """
    Fit one multivariable model for one PD-L1 measurement type.

    For IHC:
        positive_label must exactly match one of the two observed category labels.
        The other category is coded as 0; positive_label is coded as 1.

    For CPS/TPS/mRNA:
        the outcome is numeric and modelled using OLS with HC3 robust covariance.

    Returns a dictionary with model summary, coefficient table, and diagnostics.
    """
    measurement_type = str(measurement_type).strip().lower()
    continuous_covariates = list(continuous_covariates or [])
    categorical_covariates = list(categorical_covariates or [])

    if measurement_type != "ihc_status" and measurement_type not in ALLOWED_CONTINUOUS_OUTCOMES:
        raise ValueError(
            "measurement_type must be 'ihc_status', 'cps', 'tps', or 'mrna_expression'."
        )
    if minimum_residual_df < 1:
        raise ValueError("minimum_residual_df must be at least 1.")

    frame = _prepare_model_frame(
        results,
        measurement_type,
        continuous_covariates,
        categorical_covariates,
    )

    predictors, exposure_terms = _build_predictor_matrix(
        frame,
        continuous_covariates,
        categorical_covariates,
        log1p_abundance,
    )

    n = len(frame)
    parameter_count = predictors.shape[1]
    residual_df = n - parameter_count
    if residual_df < minimum_residual_df:
        raise ValueError(
            f"Only {n} complete samples for {parameter_count} model parameters. "
            f"At least {minimum_residual_df} residual degrees of freedom are required "
            "by this safeguard. Reduce the covariates or obtain more data."
        )

    model_warnings = []

    if measurement_type == "ihc_status":
        labels = frame["pd_l1_value"].astype("string").str.strip()
        observed_labels = list(pd.unique(labels.dropna()))

        if len(observed_labels) != 2:
            raise ValueError(
                "Binary logistic regression requires exactly two observed IHC categories. "
                f"Found: {observed_labels}"
            )
        if positive_label is None or str(positive_label) not in observed_labels:
            raise ValueError(
                "Set positive_label to exactly one observed IHC category, "
                f"for example one of: {observed_labels}"
            )

        y = (labels == str(positive_label)).astype(int)
        if y.nunique() != 2:
            raise ValueError("The selected IHC outcome has only one class after filtering.")

        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fitted = sm.Logit(y, predictors).fit(disp=False, maxiter=200)
                model_warnings = [str(item.message) for item in caught]
        except Exception as exc:
            raise RuntimeError(
                "Logistic regression could not be fitted. Check for separation, "
                "rare outcome categories, sparse covariate levels, and sample size. "
                f"Original error: {exc}"
            ) from exc

        coefficients = _coefficient_table(fitted, logistic=True, exposure_terms=exposure_terms)
        exposure_rows = coefficients[coefficients["is_fusobacterium_term"]]
        summary = {
            "model": "Multivariable logistic regression",
            "outcome": "PD-L1 IHC status",
            "positive_label_coded_as_1": str(positive_label),
            "reference_label_coded_as_0": next(
                label for label in observed_labels if label != str(positive_label)
            ),
            "n_complete_samples": n,
            "n_model_parameters": parameter_count,
            "pseudo_r_squared_mcfadden": float(fitted.prsquared),
            "aic": float(fitted.aic),
            "fusobacterium_adjusted_odds_ratio": (
                float(exposure_rows.iloc[0]["odds_ratio"]) if len(exposure_rows) else np.nan
            ),
            "fusobacterium_or_ci_95": (
                [
                    float(exposure_rows.iloc[0]["odds_ratio_ci_low"]),
                    float(exposure_rows.iloc[0]["odds_ratio_ci_high"]),
                ] if len(exposure_rows) else None
            ),
            "fusobacterium_p_value": (
                float(exposure_rows.iloc[0]["p_value"]) if len(exposure_rows) else np.nan
            ),
        }
    else:
        y = pd.to_numeric(frame["pd_l1_value"], errors="coerce")
        if y.isna().any():
            raise ValueError(f"{measurement_type} outcome contains non-numeric values.")
        if y.nunique() < 2:
            raise ValueError(f"{measurement_type} outcome has no variation.")

        fitted = sm.OLS(y.astype(float), predictors).fit(cov_type="HC3")
        coefficients = _coefficient_table(fitted, logistic=False, exposure_terms=exposure_terms)
        exposure_rows = coefficients[coefficients["is_fusobacterium_term"]]
        summary = {
            "model": "Multivariable OLS with HC3 robust standard errors",
            "outcome": measurement_type,
            "n_complete_samples": n,
            "n_model_parameters": parameter_count,
            "r_squared": float(fitted.rsquared),
            "adjusted_r_squared": float(fitted.rsquared_adj),
            "aic": float(fitted.aic),
            "fusobacterium_adjusted_coefficient": (
                float(exposure_rows.iloc[0]["coefficient"]) if len(exposure_rows) else np.nan
            ),
            "fusobacterium_ci_95": (
                [
                    float(exposure_rows.iloc[0]["ci_95_low"]),
                    float(exposure_rows.iloc[0]["ci_95_high"]),
                ] if len(exposure_rows) else None
            ),
            "fusobacterium_p_value": (
                float(exposure_rows.iloc[0]["p_value"]) if len(exposure_rows) else np.nan
            ),
        }

    diagnostics = {
        "complete_sample_ids": frame["sample_id"].astype(str).tolist(),
        "excluded_rows_before_model_fit": int(
            len(results["sample_level"]) - len(frame)
        ),
        "covariates_used": {
            "continuous": continuous_covariates,
            "categorical": categorical_covariates,
        },
        "log1p_abundance_used": bool(log1p_abundance),
        "model_warnings": model_warnings,
        "cautions": [
            "Complete-case analysis was used; missing covariate values were not imputed.",
            "Covariates must be selected based on biological rationale and study design, not p-value screening.",
            "The model is observational and estimates adjusted association, not causation.",
            "A small sample, separation, sparse categories, or collinearity can make estimates unreliable.",
            "The abundance predictor is sequencing-derived and compositional; it is not absolute bacterial load.",
            "For binary IHC, confirm that the positive_label coding matches the study's documented definition.",
            "For CPS, TPS, and mRNA, OLS assumes a suitable continuous outcome scale; inspect residuals and consider a justified alternative if assumptions are poor.",
            "Do not include variables measured after the outcome or potential mediators as confounders without a causal rationale.",
        ],
    }

    return {
        "summary": summary,
        "coefficients": coefficients,
        "diagnostics": diagnostics,
        "statsmodels_summary": fitted.summary().as_text(),
    }
