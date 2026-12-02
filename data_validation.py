"""
HNSCC PD-L1 Microbiome Analyzer
Data validation and quality-control module.

This module checks data structure and consistency. It does not infer
clinical PD-L1 status, convert between PD-L1 assay types, or turn missing
microbiome observations into zero abundance.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class ValidationIssue:
    severity: str
    code: str
    message: str
    affected_rows: int = 0


def _issue(severity: str, code: str, message: str, count: int = 0):
    return ValidationIssue(
        severity=severity,
        code=code,
        message=message,
        affected_rows=int(count),
    )


def validate_microbiome_data(
    microbiome: pd.DataFrame,
    abundance_type: str = "relative_abundance",
    relative_tolerance: float = 0.05,
) -> dict[str, Any]:
    """
    Validate long-format microbiome data.

    Required columns:
      sample_id, taxon, abundance

    abundance_type:
      - "relative_abundance": values should usually be between 0 and 1
        or 0 and 100; this function checks each sample's total and reports
        whether totals resemble proportions or percentages.
      - "raw_counts": values must be non-negative integers.

    Note: relative abundance sums can be below 1/100 if the table contains
    only selected taxa rather than the complete community. Such a table
    cannot be treated as a complete composition.
    """
    issues: list[ValidationIssue] = []
    required = {"sample_id", "taxon", "abundance"}
    missing = required - set(microbiome.columns)

    if missing:
        issues.append(_issue(
            "error", "MISSING_COLUMNS",
            f"Required microbiome columns missing: {sorted(missing)}"
        ))
        return {
            "valid": False,
            "issues": [asdict(x) for x in issues],
            "summary": {},
        }

    df = microbiome.copy()
    df["sample_id"] = df["sample_id"].astype("string").str.strip()
    df["taxon"] = df["taxon"].astype("string").str.strip()
    df["abundance_numeric"] = pd.to_numeric(
        df["abundance"], errors="coerce"
    )

    missing_ids = df["sample_id"].isna() | df["sample_id"].eq("")
    missing_taxa = df["taxon"].isna() | df["taxon"].eq("")
    bad_abundance = df["abundance_numeric"].isna()

    if missing_ids.any():
        issues.append(_issue(
            "error", "MISSING_SAMPLE_ID",
            "Some microbiome rows have missing or blank sample IDs.",
            missing_ids.sum()
        ))

    if missing_taxa.any():
        issues.append(_issue(
            "error", "MISSING_TAXON",
            "Some microbiome rows have missing or blank taxon names.",
            missing_taxa.sum()
        ))

    if bad_abundance.any():
        issues.append(_issue(
            "error", "NON_NUMERIC_ABUNDANCE",
            "Some abundance values are missing or non-numeric.",
            bad_abundance.sum()
        ))

    usable = df.loc[
        ~(missing_ids | missing_taxa | bad_abundance)
    ].copy()

    negative = usable["abundance_numeric"] < 0
    if negative.any():
        issues.append(_issue(
            "error", "NEGATIVE_ABUNDANCE",
            "Abundance values cannot be negative.",
            negative.sum()
        ))

    usable = usable.loc[~negative].copy()

    duplicate_pairs = usable.duplicated(
        subset=["sample_id", "taxon"], keep=False
    )
    if duplicate_pairs.any():
        issues.append(_issue(
            "warning", "DUPLICATE_SAMPLE_TAXON",
            "Multiple rows exist for the same sample_id and taxon. "
            "Confirm whether these are technical replicates or duplicate records "
            "before aggregation.",
            duplicate_pairs.sum()
        ))

    if abundance_type == "raw_counts":
        non_integer = ~np.isclose(
            usable["abundance_numeric"],
            np.round(usable["abundance_numeric"])
        )
        if non_integer.any():
            issues.append(_issue(
                "error", "NON_INTEGER_RAW_COUNTS",
                "Raw sequencing counts should be integer-valued.",
                non_integer.sum()
            ))

    elif abundance_type == "relative_abundance":
        totals = usable.groupby("sample_id")[
            "abundance_numeric"
        ].sum()

        proportion_like = np.isclose(
            totals, 1.0, atol=relative_tolerance
        )
        percent_like = np.isclose(
            totals, 100.0, atol=relative_tolerance * 100
        )

        if not (proportion_like | percent_like).all():
            issues.append(_issue(
                "warning", "RELATIVE_ABUNDANCE_TOTALS",
                "Some sample totals are not approximately 1 or 100. "
                "The file may contain a subset of taxa, unnormalized values, "
                "or mixed measurement scales. Confirm the source documentation "
                "before normalization.",
                (~(proportion_like | percent_like)).sum()
            ))

        if (usable["abundance_numeric"] > 100).any():
            issues.append(_issue(
                "error", "RELATIVE_ABUNDANCE_OUT_OF_RANGE",
                "Relative abundance values exceed 100; check whether these "
                "are raw counts or another measurement.",
                (usable["abundance_numeric"] > 100).sum()
            ))

    else:
        issues.append(_issue(
            "error", "UNKNOWN_ABUNDANCE_TYPE",
            "abundance_type must be 'relative_abundance' or 'raw_counts'."
        ))

    errors = [x for x in issues if x.severity == "error"]

    return {
        "valid": len(errors) == 0,
        "issues": [asdict(x) for x in issues],
        "summary": {
            "input_rows": int(len(microbiome)),
            "usable_rows": int(len(usable)),
            "sample_count": int(usable["sample_id"].nunique()),
            "taxon_count": int(usable["taxon"].nunique()),
            "abundance_type": abundance_type,
        },
    }


def validate_clinical_data(clinical: pd.DataFrame) -> dict[str, Any]:
    """
    Validate clinical metadata without converting PD-L1 measurement types.

    Required columns:
      sample_id, pd_l1_measurement_type, pd_l1_value

    Allowed measurement types:
      ihc_status, cps, tps, mrna_expression

    For IHC status, expected values are Positive, Negative, or Unknown.
    For CPS/TPS/mRNA, values must be numeric where provided.
    """
    issues: list[ValidationIssue] = []
    required = {
        "sample_id",
        "pd_l1_measurement_type",
        "pd_l1_value",
    }
    missing = required - set(clinical.columns)

    if missing:
        issues.append(_issue(
            "error", "MISSING_CLINICAL_COLUMNS",
            f"Required clinical columns missing: {sorted(missing)}"
        ))
        return {
            "valid": False,
            "issues": [asdict(x) for x in issues],
            "summary": {},
        }

    df = clinical.copy()
    df["sample_id"] = df["sample_id"].astype("string").str.strip()
    df["pd_l1_measurement_type"] = (
        df["pd_l1_measurement_type"]
        .astype("string").str.strip().str.lower()
    )

    missing_id = df["sample_id"].isna() | df["sample_id"].eq("")
    if missing_id.any():
        issues.append(_issue(
            "error", "MISSING_CLINICAL_SAMPLE_ID",
            "Clinical rows contain missing or blank sample IDs.",
            missing_id.sum()
        ))

    duplicates = df["sample_id"].duplicated(keep=False) & ~missing_id
    if duplicates.any():
        issues.append(_issue(
            "error", "DUPLICATE_CLINICAL_SAMPLE",
            "Clinical metadata must have one row per sample for this workflow. "
            "Resolve duplicate sample records or define a documented aggregation rule.",
            duplicates.sum()
        ))

    allowed = {
        "ihc_status", "cps", "tps", "mrna_expression"
    }
    unknown_type = ~df["pd_l1_measurement_type"].isin(allowed)
    if unknown_type.any():
        issues.append(_issue(
            "error", "UNKNOWN_PD_L1_MEASUREMENT_TYPE",
            "Use ihc_status, cps, tps, or mrna_expression.",
            unknown_type.sum()
        ))

    for measurement_type in ("cps", "tps", "mrna_expression"):
        mask = df["pd_l1_measurement_type"].eq(measurement_type)
        if mask.any():
            numeric = pd.to_numeric(df.loc[mask, "pd_l1_value"], errors="coerce")
            invalid = numeric.isna()
            if invalid.any():
                issues.append(_issue(
                    "error", f"NON_NUMERIC_{measurement_type.upper()}",
                    f"{measurement_type} measurements must be numeric.",
                    invalid.sum()
                ))

            if measurement_type in {"cps", "tps"} and (numeric.dropna() < 0).any():
                issues.append(_issue(
                    "error", f"NEGATIVE_{measurement_type.upper()}",
                    f"{measurement_type} values cannot be negative.",
                    (numeric.dropna() < 0).sum()
                ))

    ihc_mask = df["pd_l1_measurement_type"].eq("ihc_status")
    if ihc_mask.any():
        values = (
            df.loc[ihc_mask, "pd_l1_value"]
            .astype("string").str.strip().str.lower()
        )
        allowed_status = {"positive", "negative", "unknown"}
        invalid = ~values.isin(allowed_status) & values.notna()
        if invalid.any():
            issues.append(_issue(
                "error", "INVALID_IHC_STATUS",
                "IHC status must be Positive, Negative, or Unknown.",
                invalid.sum()
            ))

    errors = [x for x in issues if x.severity == "error"]

    return {
        "valid": len(errors) == 0,
        "issues": [asdict(x) for x in issues],
        "summary": {
            "input_rows": int(len(df)),
            "unique_samples": int(df["sample_id"].nunique()),
            "measurement_types": sorted(
                df["pd_l1_measurement_type"].dropna().unique().tolist()
            ),
        },
    }


def validate_sample_matching(
    microbiome: pd.DataFrame,
    clinical: pd.DataFrame,
) -> dict[str, Any]:
    """
    Report sample overlap between two already-loaded tables.

    This reports overlap only. It does not infer missing taxa as zero.
    """
    if "sample_id" not in microbiome.columns:
        raise ValueError("Microbiome table requires sample_id.")

    if "sample_id" not in clinical.columns:
        raise ValueError("Clinical table requires sample_id.")

    micro_ids = set(
        microbiome["sample_id"].dropna().astype(str).str.strip()
    )
    clinical_ids = set(
        clinical["sample_id"].dropna().astype(str).str.strip()
    )

    shared = micro_ids & clinical_ids

    return {
        "microbiome_sample_count": len(micro_ids),
        "clinical_sample_count": len(clinical_ids),
        "matched_sample_count": len(shared),
        "microbiome_only_samples": sorted(micro_ids - clinical_ids),
        "clinical_only_samples": sorted(clinical_ids - micro_ids),
        "matched_sample_ids": sorted(shared),
    }
