"""
Fusobacterium abundance and prevalence analysis for HNSCC–PD-L1 data.

Expected inputs
---------------
microbiome: long-format DataFrame with columns:
    sample_id, taxon, abundance
clinical: DataFrame with columns:
    sample_id, pd_l1_measurement_type, pd_l1_value

abundance_type:
    "relative_abundance" : abundance is already a within-sample proportion or percentage.
    "raw_counts"          : abundance contains raw read counts; the function calculates
                            relative abundance using the total counts across all taxa
                            recorded for each sample.

Important:
- Missing Fusobacterium rows are not assumed to be zero unless
  absence_means_zero=True. Use that option only when the input is a complete
  feature table in which omitted taxa are genuinely encoded as absent/zero.
- Raw sequencing counts and relative abundances are not absolute bacterial loads.
- IHC status is compared as categories. CPS, TPS, and mRNA expression are treated
  as continuous measurements and assessed with Spearman correlation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr


REQUIRED_MICROBIOME = {"sample_id", "taxon", "abundance"}
REQUIRED_CLINICAL = {"sample_id", "pd_l1_measurement_type", "pd_l1_value"}


def analyse_fusobacterium(
    microbiome: pd.DataFrame,
    clinical: pd.DataFrame,
    abundance_type: str = "relative_abundance",
    absence_means_zero: bool = False,
    genus_keyword: str = "fusobacterium",
) -> dict:
    """
    Return sample-level values, summaries, and exploratory statistical tests.

    The function does not silently convert unreported taxa to zero.
    """
    abundance_type = abundance_type.strip().lower()
    if abundance_type not in {"relative_abundance", "raw_counts"}:
        raise ValueError("abundance_type must be 'relative_abundance' or 'raw_counts'.")

    missing_micro = REQUIRED_MICROBIOME - set(microbiome.columns)
    missing_clin = REQUIRED_CLINICAL - set(clinical.columns)
    if missing_micro:
        raise ValueError(f"Microbiome data is missing columns: {sorted(missing_micro)}")
    if missing_clin:
        raise ValueError(f"Clinical data is missing columns: {sorted(missing_clin)}")

    micro = microbiome.copy()
    clin = clinical.copy()

    micro["sample_id"] = micro["sample_id"].astype("string").str.strip()
    micro["taxon"] = micro["taxon"].astype("string").str.strip()
    micro["abundance"] = pd.to_numeric(micro["abundance"], errors="coerce")
    clin["sample_id"] = clin["sample_id"].astype("string").str.strip()
    clin["pd_l1_measurement_type"] = (
        clin["pd_l1_measurement_type"].astype("string").str.strip().str.lower()
    )

    if micro["sample_id"].isna().any() or micro["taxon"].isna().any():
        raise ValueError("Microbiome data contains missing sample_id or taxon values.")
    if micro["abundance"].isna().any():
        raise ValueError("Microbiome abundance contains missing or non-numeric values.")
    if (micro["abundance"] < 0).any():
        raise ValueError("Negative abundance values are not valid.")
    if clin["sample_id"].isna().any():
        raise ValueError("Clinical data contains missing sample_id values.")
    if clin["sample_id"].duplicated().any():
        raise ValueError("Clinical data must contain no more than one row per sample_id.")

    duplicate_pairs = micro.duplicated(["sample_id", "taxon"], keep=False)
    if duplicate_pairs.any():
        raise ValueError(
            "Duplicate sample_id/taxon rows found. Aggregate or resolve them before analysis."
        )

    # Convert raw counts to within-sample relative abundance (%).
    if abundance_type == "raw_counts":
        totals = micro.groupby("sample_id")["abundance"].transform("sum")
        if (totals <= 0).any():
            raise ValueError("At least one sample has a zero total count.")
        micro["analysis_abundance"] = micro["abundance"] / totals * 100.0
        abundance_label = "Relative abundance (%) calculated from raw counts"
    else:
        micro["analysis_abundance"] = micro["abundance"]
        abundance_label = "Provided relative abundance (original scale)"

    # Select genus-level rows; case-insensitive matching allows e.g. "g__Fusobacterium".
    is_fuso = micro["taxon"].str.contains(genus_keyword, case=False, na=False, regex=False)
    fuso_rows = micro.loc[is_fuso, ["sample_id", "analysis_abundance"]].copy()
    fuso_by_sample = (
        fuso_rows.groupby("sample_id", as_index=False)["analysis_abundance"]
        .sum()
        .rename(columns={"analysis_abundance": "fusobacterium_abundance"})
    )
    fuso_by_sample["fusobacterium_recorded"] = True

    # Only explicit rows with abundance == 0 count as explicit non-detection.
    explicit_zero_ids = set(
        fuso_rows.loc[fuso_rows["analysis_abundance"] == 0, "sample_id"].astype(str)
    )
    all_micro_ids = set(micro["sample_id"].astype(str))
    fuso_ids = set(fuso_by_sample["sample_id"].astype(str))
    clinical_ids = set(clin["sample_id"].astype(str))
    matched_ids = all_micro_ids & clinical_ids

    sample_level = clin.loc[clin["sample_id"].astype(str).isin(matched_ids)].copy()
    sample_level["sample_id"] = sample_level["sample_id"].astype("string")
    sample_level = sample_level.merge(fuso_by_sample, on="sample_id", how="left")

    if absence_means_zero:
        sample_level["fusobacterium_abundance"] = (
            sample_level["fusobacterium_abundance"].fillna(0.0)
        )
        sample_level["fusobacterium_recorded"] = (
            sample_level["fusobacterium_recorded"].fillna(False)
        )
        sample_level["detection_status"] = np.where(
            sample_level["fusobacterium_abundance"] > 0, "Detected", "Not detected"
        )
        prevalence_denominator = len(sample_level)
        prevalence_note = (
            "Prevalence calculated across matched samples; missing Fusobacterium rows "
            "were treated as zero because absence_means_zero=True was explicitly selected."
        )
    else:
        sample_level["detection_status"] = np.where(
            sample_level["fusobacterium_recorded"].fillna(False),
            np.where(sample_level["fusobacterium_abundance"].fillna(0) > 0,
                     "Detected", "Explicit zero"),
            "Unreported / unknown",
        )
        prevalence_denominator = int(
            sample_level["detection_status"].isin(["Detected", "Explicit zero"]).sum()
        )
        prevalence_note = (
            "Prevalence uses only matched samples with an explicit Fusobacterium row. "
            "Samples without such a row are classified as unreported/unknown, not zero."
        )

    sample_level["fusobacterium_recorded"] = (
        sample_level["fusobacterium_recorded"].fillna(False).astype(bool)
    )

    # Summaries are kept separate by PD-L1 measurement type.
    group_summaries = []
    prevalence_summaries = []
    test_results = []

    for measurement_type, subset in sample_level.groupby(
        "pd_l1_measurement_type", dropna=False
    ):
        measurement_type = str(measurement_type)
        values = pd.to_numeric(subset["pd_l1_value"], errors="coerce")

        if measurement_type == "ihc_status":
            subset = subset.copy()
            subset["pd_l1_group"] = subset["pd_l1_value"].astype("string").str.strip()
            for group, group_df in subset.groupby("pd_l1_group", dropna=False):
                observed = group_df["fusobacterium_abundance"].dropna()
                group_summaries.append({
                    "measurement_type": measurement_type,
                    "pd_l1_group": str(group),
                    "n_samples_with_abundance": int(observed.size),
                    "median_fusobacterium_abundance": (
                        float(observed.median()) if observed.size else np.nan
                    ),
                    "mean_fusobacterium_abundance": (
                        float(observed.mean()) if observed.size else np.nan
                    ),
                })
                eligible = group_df["detection_status"].isin(["Detected", "Explicit zero"])
                eligible_df = group_df.loc[eligible]
                denom = len(eligible_df)
                detected = int((eligible_df["detection_status"] == "Detected").sum())
                prevalence_summaries.append({
                    "measurement_type": measurement_type,
                    "pd_l1_group": str(group),
                    "n_with_known_detection_status": denom,
                    "n_detected": detected,
                    "prevalence_percent": (100 * detected / denom) if denom else np.nan,
                })

            # Exploratory Mann–Whitney U for exactly two non-empty IHC groups.
            valid_groups = [
                g["fusobacterium_abundance"].dropna().to_numpy()
                for _, g in subset.groupby("pd_l1_group")
            ]
            labels = list(subset["pd_l1_group"].dropna().unique())
            if len(valid_groups) == 2 and all(len(x) for x in valid_groups):
                stat, pvalue = mannwhitneyu(
                    valid_groups[0], valid_groups[1], alternative="two-sided"
                )
                test_results.append({
                    "measurement_type": measurement_type,
                    "test": "Mann–Whitney U (exploratory)",
                    "groups": " vs ".join(map(str, labels)),
                    "statistic": float(stat),
                    "p_value": float(pvalue),
                    "n_total": int(sum(len(x) for x in valid_groups)),
                })
        elif measurement_type in {"cps", "tps", "mrna_expression"}:
            valid = subset.assign(_pd_l1_numeric=values).dropna(
                subset=["_pd_l1_numeric", "fusobacterium_abundance"]
            )
            if len(valid) >= 3 and valid["_pd_l1_numeric"].nunique() > 1:
                rho, pvalue = spearmanr(
                    valid["_pd_l1_numeric"], valid["fusobacterium_abundance"]
                )
                test_results.append({
                    "measurement_type": measurement_type,
                    "test": "Spearman correlation (exploratory)",
                    "groups": "continuous PD-L1 value",
                    "statistic": float(rho),
                    "p_value": float(pvalue),
                    "n_total": int(len(valid)),
                })
            observed = subset["fusobacterium_abundance"].dropna()
            group_summaries.append({
                "measurement_type": measurement_type,
                "pd_l1_group": "All numeric values (not grouped)",
                "n_samples_with_abundance": int(observed.size),
                "median_fusobacterium_abundance": (
                    float(observed.median()) if observed.size else np.nan
                ),
                "mean_fusobacterium_abundance": (
                    float(observed.mean()) if observed.size else np.nan
                ),
            })
        else:
            test_results.append({
                "measurement_type": measurement_type,
                "test": "Not run",
                "groups": "Unsupported or unspecified measurement type",
                "statistic": np.nan,
                "p_value": np.nan,
                "n_total": 0,
            })

    matched_without_fuso_row = sorted(matched_ids - fuso_ids)
    unmatched_microbiome = sorted(all_micro_ids - clinical_ids)
    unmatched_clinical = sorted(clinical_ids - all_micro_ids)

    return {
        "sample_level": sample_level,
        "group_summary": pd.DataFrame(group_summaries),
        "prevalence_summary": pd.DataFrame(prevalence_summaries),
        "test_summary": pd.DataFrame(test_results),
        "metadata": {
            "abundance_label": abundance_label,
            "matched_sample_count": len(matched_ids),
            "matched_samples_without_fusobacterium_row": matched_without_fuso_row,
            "unmatched_microbiome_sample_ids": unmatched_microbiome,
            "unmatched_clinical_sample_ids": unmatched_clinical,
            "prevalence_denominator_note": prevalence_note,
            "explicit_zero_sample_ids": sorted(explicit_zero_ids),
            "prevalence_denominator_count": prevalence_denominator,
            "warning": (
                "Exploratory single-genus analysis only. Relative abundance is compositional "
                "and is not absolute bacterial load. These tests do not adjust for confounders, "
                "multiple comparisons, sequencing batch, or study design."
            ),
        },
    }
