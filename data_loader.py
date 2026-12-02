
"""
HNSCC PD-L1 Microbiome Analyzer
Public Dataset Loader

Loads, validates and matches Fusobacterium microbiome
abundance data with PD-L1 clinical metadata.
"""

from pathlib import Path
from urllib.parse import urlparse
import re

import pandas as pd
import requests


# Project directories
DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

MICROBIOME_REQUIRED = {
    "sample_id",
    "taxon",
    "abundance"
}

CLINICAL_REQUIRED = {
    "sample_id",
    "pd_l1_measurement_type",
    "pd_l1_value"
}


def ensure_data_directories():
    """Create data directories."""

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def safe_filename(filename):
    """Prevent unsafe filenames."""

    name = Path(filename).name
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)

    if not name or name in {".", ".."}:
        raise ValueError("Invalid filename")

    return name


def download_public_file(
    url,
    filename,
    output_dir=RAW_DIR,
    timeout=60
):
    """Download a publicly accessible HTTPS data file."""

    parsed = urlparse(url)

    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError("A valid HTTPS download URL is required.")

    ensure_data_directories()
    output_dir.mkdir(parents=True, exist_ok=True)

    destination = output_dir / safe_filename(filename)

    response = requests.get(
        url,
        timeout=timeout,
        stream=True,
        headers={
            "User-Agent": "HNSCC-PDL1-Microbiome-Analyzer/1.0"
        }
    )

    response.raise_for_status()

    content_type = response.headers.get(
        "Content-Type", ""
    ).lower()

    if "text/html" in content_type:
        raise ValueError(
            "This is a webpage, not a direct data download URL."
        )

    with destination.open("wb") as file:

        for chunk in response.iter_content(
            chunk_size=1024 * 1024
        ):

            if chunk:
                file.write(chunk)

    if destination.stat().st_size == 0:
        destination.unlink(missing_ok=True)
        raise ValueError("Downloaded file is empty.")

    return destination


def load_table(file_path, sep=None):
    """Load CSV or TSV data."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(path)

    if sep is None:
        sep = (
            "\t"
            if path.suffix.lower() in {".tsv", ".txt"}
            else ","
        )

    frame = pd.read_csv(path, sep=sep)

    frame.columns = [
        str(column).strip().lower().replace(" ", "_")
        for column in frame.columns
    ]

    return frame


def validate_microbiome_table(frame):
    """Validate microbiome abundance data."""

    missing = MICROBIOME_REQUIRED - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing microbiome columns: {sorted(missing)}"
        )

    result = frame.copy()

    result["sample_id"] = (
        result["sample_id"].astype("string").str.strip()
    )

    result["taxon"] = (
        result["taxon"].astype("string").str.strip()
    )

    result["abundance"] = pd.to_numeric(
        result["abundance"],
        errors="coerce"
    )

    if result[
        ["sample_id", "taxon", "abundance"]
    ].isna().any().any():

        raise ValueError(
            "Missing sample IDs, taxa or numeric abundance values."
        )

    if (result["abundance"] < 0).any():
        raise ValueError("Negative abundance values are invalid.")

    if result["sample_id"].eq("").any():
        raise ValueError("Empty sample IDs found.")

    if result["taxon"].eq("").any():
        raise ValueError("Empty taxon names found.")

    return result


def validate_clinical_table(frame):
    """Validate PD-L1 clinical metadata."""

    missing = CLINICAL_REQUIRED - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing clinical columns: {sorted(missing)}"
        )

    result = frame.copy()

    result["sample_id"] = (
        result["sample_id"].astype("string").str.strip()
    )

    result["pd_l1_measurement_type"] = (
        result["pd_l1_measurement_type"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    if result["sample_id"].isna().any():
        raise ValueError("Missing clinical sample IDs.")

    if result["sample_id"].eq("").any():
        raise ValueError("Empty clinical sample IDs.")

    if result["sample_id"].duplicated().any():
        raise ValueError(
            "Duplicate clinical sample IDs found."
        )

    allowed_types = {
        "ihc_status",
        "cps",
        "tps",
        "mrna_expression"
    }

    unknown = (
        set(result["pd_l1_measurement_type"].dropna())
        - allowed_types
    )

    if unknown:
        raise ValueError(
            f"Unsupported PD-L1 measurement types: {unknown}"
        )

    return result


def match_microbiome_and_clinical(
    microbiome,
    clinical
):
    """Match Fusobacterium data with clinical metadata."""

    micro = validate_microbiome_table(microbiome)
    clin = validate_clinical_table(clinical)

    # Extract Fusobacterium records
    fusobacterium = micro[
        micro["taxon"].str.contains(
            "Fusobacterium",
            case=False,
            na=False
        )
    ].copy()

    # Aggregate abundance within each sample
    fuso_summary = (
        fusobacterium
        .groupby("sample_id", as_index=False)["abundance"]
        .sum()
        .rename(
            columns={
                "abundance": "fusobacterium_abundance"
            }
        )
    )

    # Exact sample matching
    matched = clin.merge(
        fuso_summary,
        on="sample_id",
        how="inner",
        validate="one_to_one"
    )

    report = {
        "clinical_samples": clin["sample_id"].nunique(),

        "microbiome_samples": (
            micro["sample_id"].nunique()
        ),

        "fusobacterium_samples": (
            fuso_summary["sample_id"].nunique()
        ),

        "matched_samples": (
            matched["sample_id"].nunique()
        ),

        "unmatched_clinical_samples": sorted(
            set(clin["sample_id"])
            - set(fuso_summary["sample_id"])
        ),

        "unmatched_microbiome_samples": sorted(
            set(fuso_summary["sample_id"])
            - set(clin["sample_id"])
        )
    }

    return matched, report


def save_validated_tables(microbiome, clinical):
    """Save validated input tables."""

    ensure_data_directories()

    micro = validate_microbiome_table(microbiome)
    clin = validate_clinical_table(clinical)

    micro_path = (
        PROCESSED_DIR / "microbiome_standardized.csv"
    )

    clinical_path = (
        PROCESSED_DIR / "clinical_standardized.csv"
    )

    micro.to_csv(micro_path, index=False)
    clin.to_csv(clinical_path, index=False)

    return micro_path, clinical_path
