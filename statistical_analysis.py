"""
Exploratory statistical analysis for HNSCC PD-L1 / Fusobacterium data.

Input:
    results: dictionary returned by analyse_fusobacterium() in abundance_analysis.py.

Analyses:
- PD-L1 IHC status: Mann–Whitney U test for two independent groups,
  rank-biserial effect size, and bootstrap CI for the difference in medians.
- Continuous PD-L1 measures (CPS, TPS, mRNA): Spearman correlation and
  bootstrap confidence interval for rho.
- Benjamini–Hochberg adjusted p-values across the tests performed.

Cautions:
- This is exploratory and unadjusted for clinical confounders.
- Mann–Whitney tests distributions, not necessarily medians alone.
- Bootstrap intervals can be unstable with very small samples.
- Do not interpret p-values without considering sample size, study design,
  compositionality, measurement method, and multiple-testing burden.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from statsmodels.stats.multitest import multipletests


def _get_sample_level(results: dict) -> pd.DataFrame:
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

    frame["fusobacterium_abundance"] = pd.to_numeric(
        frame["fusobacterium_abundance"], errors="coerce"
    )
    frame["pd_l1_measurement_type"] = (
        frame["pd_l1_measurement_type"].astype("string").str.lower()
    )
    return frame


def _bootstrap_median_difference(
    group_a: np.ndarray,
    group_b: np.ndarray,
    n_resamples: int = 5000,
    confidence_level: float = 0.95,
    random_state: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap CI for median(group_a) - median(group_b)."""
    if len(group_a) < 2 or len(group_b) < 2:
        return np.nan, np.nan

    rng = np.random.default_rng(random_state)
    differences = np.empty(n_resamples, dtype=float)

    for i in range(n_resamples):
        sample_a = rng.choice(group_a, size=len(group_a), replace=True)
        sample_b = rng.choice(group_b, size=len(group_b), replace=True)
        differences[i] = np.median(sample_a) - np.median(sample_b)

    alpha = 1.0 - confidence_level
    low, high = np.quantile(differences, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def _bootstrap_spearman_ci(
    x: np.ndarray,
    y: np.ndarray,
    n_resamples: int = 5000,
    confidence_level: float = 0.95,
    random_state: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap CI for Spearman rho, resampling paired observations."""
    if len(x) < 4 or len(y) != len(x):
        return np.nan, np.nan

    rng = np.random.default_rng(random_state)
    estimates = []

    for _ in range(n_resamples):
        indices = rng.integers(0, len(x), size=len(x))
        xb, yb = x[indices], y[indices]
        if np.unique(xb).size > 1 and np.unique(yb).size > 1:
            rho = spearmanr(xb, yb).statistic
            if np.isfinite(rho):
                estimates.append(float(rho))

    if len(estimates) < max(100, int(0.5 * n_resamples)):
        return np.nan, np.nan

    alpha = 1.0 - confidence_level
    low, high = np.quantile(estimates, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def run_statistical_analysis(
    results: dict,
    n_resamples: int = 5000,
    confidence_level: float = 0.95,
    random_state: int = 42,
) -> dict:
    """
    Run exploratory tests using the matched sample-level table.

    Returns:
        {
            "test_results": DataFrame,
            "descriptive_statistics": DataFrame,
            "interpretation_notes": list[str]
        }
    """
    if n_resamples < 100:
        raise ValueError("Use at least 100 bootstrap resamples.")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must be between 0 and 1.")

    frame = _get_sample_level(results)
    test_rows = []
    descriptive_rows = []

    # Categorical PD-L1 IHC status: only test if there are exactly two observed groups.
    ihc = frame[frame["pd_l1_measurement_type"] == "ihc_status"].copy()
    if not ihc.empty:
        ihc["pd_l1_group"] = ihc["pd_l1_value"].astype("string").str.strip()
        ihc = ihc.dropna(subset=["pd_l1_group", "fusobacterium_abundance"])

        for group, subset in ihc.groupby("pd_l1_group"):
            vals = subset["fusobacterium_abundance"].to_numpy(dtype=float)
            descriptive_rows.append({
                "measurement_type": "ihc_status",
                "group": str(group),
                "n": int(len(vals)),
                "median": float(np.median(vals)) if len(vals) else np.nan,
                "q1": float(np.quantile(vals, 0.25)) if len(vals) else np.nan,
                "q3": float(np.quantile(vals, 0.75)) if len(vals) else np.nan,
                "mean": float(np.mean(vals)) if len(vals) else np.nan,
            })

        groups = [
            (str(group), subset["fusobacterium_abundance"].to_numpy(dtype=float))
            for group, subset in ihc.groupby("pd_l1_group")
        ]
        if len(groups) == 2 and all(len(values) >= 2 for _, values in groups):
            label_a, a = groups[0]
            label_b, b = groups[1]
            test = mannwhitneyu(a, b, alternative="two-sided", method="auto")

            # Positive value means values in group A tend to be higher than group B.
            n_a, n_b = len(a), len(b)
            rank_biserial = (2.0 * float(test.statistic) / (n_a * n_b)) - 1.0
            median_difference = float(np.median(a) - np.median(b))
            ci_low, ci_high = _bootstrap_median_difference(
                a, b, n_resamples, confidence_level, random_state
            )

            test_rows.append({
                "measurement_type": "ihc_status",
                "test": "Mann–Whitney U",
                "comparison": f"{label_a} minus {label_b}",
                "n_group_a": n_a,
                "n_group_b": n_b,
                "statistic": float(test.statistic),
                "effect_size": rank_biserial,
                "effect_size_name": "Rank-biserial correlation",
                "median_difference": median_difference,
                "median_difference_ci_low": ci_low,
                "median_difference_ci_high": ci_high,
                "confidence_level": confidence_level,
                "p_value": float(test.pvalue),
            })
        elif len(groups) > 2:
            test_rows.append({
                "measurement_type": "ihc_status",
                "test": "Not run",
                "comparison": "More than two IHC categories",
                "p_value": np.nan,
                "note": "Use a prespecified multi-group method; no pairwise tests run automatically.",
            })
        elif len(groups) == 1:
            test_rows.append({
                "measurement_type": "ihc_status",
                "test": "Not run",
                "comparison": "Only one IHC category has usable abundance values",
                "p_value": np.nan,
            })

    # Continuous PD-L1 values: retain their original scale and avoid arbitrary cutoffs.
    for measurement_type in ("cps", "tps", "mrna_expression"):
        subset = frame[frame["pd_l1_measurement_type"] == measurement_type].copy()
        subset["pd_l1_numeric"] = pd.to_numeric(subset["pd_l1_value"], errors="coerce")
        subset = subset.dropna(subset=["pd_l1_numeric", "fusobacterium_abundance"])

        if subset.empty:
            continue

        x = subset["pd_l1_numeric"].to_numpy(dtype=float)
        y = subset["fusobacterium_abundance"].to_numpy(dtype=float)

        descriptive_rows.append({
            "measurement_type": measurement_type,
            "group": "All usable observations",
            "n": int(len(subset)),
            "median": float(np.median(y)),
            "q1": float(np.quantile(y, 0.25)),
            "q3": float(np.quantile(y, 0.75)),
            "mean": float(np.mean(y)),
        })

        if len(subset) >= 3 and np.unique(x).size > 1 and np.unique(y).size > 1:
            test = spearmanr(x, y)
            ci_low, ci_high = _bootstrap_spearman_ci(
                x, y, n_resamples, confidence_level, random_state
            )
            test_rows.append({
                "measurement_type": measurement_type,
                "test": "Spearman correlation",
                "comparison": f"{measurement_type} vs Fusobacterium abundance",
                "n_group_a": int(len(subset)),
                "n_group_b": np.nan,
                "statistic": float(test.statistic),
                "effect_size": float(test.statistic),
                "effect_size_name": "Spearman rho",
                "median_difference": np.nan,
                "median_difference_ci_low": ci_low,
                "median_difference_ci_high": ci_high,
                "confidence_level": confidence_level,
                "p_value": float(test.pvalue),
            })
        else:
            test_rows.append({
                "measurement_type": measurement_type,
                "test": "Not run",
                "comparison": "Insufficient observations or no variation",
                "p_value": np.nan,
                "note": "At least three complete pairs and variation in both variables are required.",
            })

    test_results = pd.DataFrame(test_rows)
    if not test_results.empty and "p_value" in test_results.columns:
        valid = test_results["p_value"].notna()
        test_results["p_value_bh_adjusted"] = np.nan
        if valid.any():
            test_results.loc[valid, "p_value_bh_adjusted"] = multipletests(
                test_results.loc[valid, "p_value"].astype(float).to_numpy(),
                method="fdr_bh",
            )[1]

    notes = [
        "All tests are exploratory and unadjusted for age, smoking, tumour stage, treatment, sequencing batch, or other confounders.",
        "The Mann–Whitney U test compares distributions; it should not automatically be described as a test of medians unless additional assumptions hold.",
        "The rank-biserial effect size is oriented to the first group in the reported comparison: positive values indicate higher ranks in that group.",
        "Bootstrap confidence intervals are percentile intervals and may be unstable for small samples or highly tied data.",
        "Benjamini–Hochberg adjusted p-values account for the tests returned by this module only; they do not correct for analyses performed elsewhere.",
        "Relative abundance is compositional and is not absolute bacterial load. Interpret associations in the context of sequencing and study design.",
        "PD-L1 IHC status, CPS, TPS, and mRNA expression are analysed separately and are not interchangeable measurements.",
    ]

    return {
        "test_results": test_results,
        "descriptive_statistics": pd.DataFrame(descriptive_rows),
        "interpretation_notes": notes,
    }
