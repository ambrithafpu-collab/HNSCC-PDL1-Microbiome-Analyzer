
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from scipy.stats import mannwhitneyu, fisher_exact, spearmanr

st.set_page_config(
    page_title="HNSCC PD-L1 Microbiome Analyzer",
    page_icon="🧬",
    layout="wide"
)

st.title("🧬 HNSCC PD-L1 Microbiome Analyzer")

st.markdown("""
### Fusobacterium and PD-L1 Association Analysis

Investigate microbial abundance and prevalence in
PD-L1-positive and PD-L1-negative HNSCC samples.
""")

st.info(
    "Upload sample-matched microbiome and clinical "
    "metadata. No patient results are fabricated."
)

# -----------------------------
# SIDEBAR
# -----------------------------

st.sidebar.header("Research settings")

organism = st.sidebar.selectbox(
    "Target microorganism",
    ["Fusobacterium"]
)

abundance_type = st.sidebar.selectbox(
    "Abundance measurement",
    ["Relative abundance", "Raw counts"]
)

# -----------------------------
# DATA UPLOAD
# -----------------------------

st.header("1. Upload research datasets")

microbiome_file = st.file_uploader(
    "Upload microbiome abundance CSV",
    type=["csv"]
)

clinical_file = st.file_uploader(
    "Upload clinical metadata CSV",
    type=["csv"]
)

if microbiome_file and clinical_file:

    microbiome = pd.read_csv(microbiome_file)
    clinical = pd.read_csv(clinical_file)

    st.subheader("Dataset preview")

    col1, col2 = st.columns(2)

    with col1:
        st.write("Microbiome data")
        st.dataframe(microbiome.head())

    with col2:
        st.write("Clinical metadata")
        st.dataframe(clinical.head())

    # -----------------------------
    # VALIDATE DATA
    # -----------------------------

    required_microbiome = {
        "sample_id", "taxon", "abundance"
    }

    required_clinical = {
        "sample_id", "pd_l1_status"
    }

    if not required_microbiome.issubset(microbiome.columns):
        st.error(
            "Microbiome CSV requires: sample_id, "
            "taxon, abundance"
        )
        st.stop()

    if not required_clinical.issubset(clinical.columns):
        st.error(
            "Clinical CSV requires: sample_id, pd_l1_status"
        )
        st.stop()

    # Ensure one clinical record per sample
    clinical["sample_id"] = (
        clinical["sample_id"].astype(str).str.strip()
    )

    if clinical["sample_id"].duplicated().any():
        st.error(
            "Clinical metadata contains duplicate sample IDs. "
            "Resolve these before analysis."
        )
        st.stop()

    microbiome["sample_id"] = (
        microbiome["sample_id"].astype(str).str.strip()
    )

    microbiome["taxon"] = (
        microbiome["taxon"].astype(str).str.strip()
    )

    microbiome["abundance"] = pd.to_numeric(
        microbiome["abundance"], errors="coerce"
    )

    if microbiome["abundance"].isna().any():
        st.error("Abundance contains missing or non-numeric values.")
        st.stop()

    if (microbiome["abundance"] < 0).any():
        st.error("Abundance cannot contain negative values.")
        st.stop()

    # Standardize clinical labels
    clinical["pd_l1_status"] = (
        clinical["pd_l1_status"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    clinical["pd_l1_status"] = (
        clinical["pd_l1_status"].replace({
            "positive": "Positive",
            "negative": "Negative",
            "unknown": "Unknown"
        })
    )

    if not clinical["pd_l1_status"].isin(
        ["Positive", "Negative", "Unknown"]
    ).all():
        st.error(
            "Use Positive, Negative, or Unknown "
            "for pd_l1_status."
        )
        st.stop()

    # -----------------------------
    # FILTER FUSOBACTERIUM
    # -----------------------------

    fusobacterium = microbiome[
        microbiome["taxon"].str.contains(
            "Fusobacterium", case=False, na=False
        )
    ].copy()

    if fusobacterium.empty:
        st.warning(
            "No Fusobacterium records were found. "
            "Check the taxonomic names in your dataset."
        )
        st.stop()

    # Sum multiple Fusobacterium entries per sample
    abundance = (
        fusobacterium.groupby("sample_id")["abundance"]
        .sum()
        .reset_index()
    )

    abundance.rename(
        columns={"abundance": "fusobacterium_abundance"},
        inplace=True
    )

    # Match microbiome and clinical data
    analysis = clinical.merge(
        abundance,
        on="sample_id",
        how="left",
        validate="one_to_one",
        indicator=True
    )

    unmatched = analysis["_merge"] != "both"

    st.warning(
        f"{unmatched.sum()} clinical samples have no "
        "matching Fusobacterium record. They are not "
        "automatically classified as zero abundance."
    )

    # Only observed matched records enter this analysis
    analysis = analysis[
        analysis["_merge"] == "both"
    ].drop(columns="_merge")

    analysis = analysis[
        analysis["pd_l1_status"].isin(
            ["Positive", "Negative"]
        )
    ]

    if analysis.empty:
        st.warning(
            "No matched samples with known PD-L1 status "
            "are available for analysis."
        )
        st.stop()

    # -----------------------------
    # SUMMARY METRICS
    # -----------------------------

    st.header("2. Cohort overview")

    positive = analysis[
        analysis["pd_l1_status"] == "Positive"
    ]

    negative = analysis[
        analysis["pd_l1_status"] == "Negative"
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric("Matched samples", len(analysis))
    c2.metric("PD-L1 Positive", len(positive))
    c3.metric("PD-L1 Negative", len(negative))

    # -----------------------------
    # ABUNDANCE VISUALIZATION
    # -----------------------------

    st.header("3. Fusobacterium abundance")

    fig = px.box(
        analysis,
        x="pd_l1_status",
        y="fusobacterium_abundance",
        color="pd_l1_status",
        points="all",
        title="Fusobacterium abundance by PD-L1 status",
        labels={
            "pd_l1_status": "PD-L1 status",
            "fusobacterium_abundance": abundance_type
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    # -----------------------------
    # DESCRIPTIVE STATISTICS
    # -----------------------------

    st.subheader("Group-wise abundance summary")

    summary = (
        analysis.groupby("pd_l1_status")[
            "fusobacterium_abundance"
        ]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
    )

    st.dataframe(summary, use_container_width=True)

    # -----------------------------
    # MANN-WHITNEY TEST
    # -----------------------------

    st.header("4. Statistical comparison")

    if len(positive) >= 1 and len(negative) >= 1:

        statistic, p_value = mannwhitneyu(
            positive["fusobacterium_abundance"],
            negative["fusobacterium_abundance"],
            alternative="two-sided"
        )

        st.metric(
            "Mann-Whitney U p-value",
            f"{p_value:.5g}"
        )

        st.write("U statistic:", statistic)

        if p_value < 0.05:
            st.success(
                "Evidence of a difference in abundance "
                "between the two groups."
            )
        else:
            st.info(
                "No statistically significant difference "
                "was detected at the 0.05 threshold."
            )

    else:
        st.warning(
            "Both PD-L1 groups require samples."
        )

    # -----------------------------
    # EXPORT
    # -----------------------------

    st.header("5. Export results")

    st.download_button(
        "Download matched analysis data",
        analysis.to_csv(index=False),
        file_name="fusobacterium_pd_l1_analysis.csv",
        mime="text/csv"
    )

    st.download_button(
        "Download group summary",
        summary.to_csv(index=False),
        file_name="fusobacterium_group_summary.csv",
        mime="text/csv"
    )

else:

    st.markdown("""
    ### Required CSV formats

    **Microbiome file**

    `sample_id`, `taxon`, `abundance`

    **Clinical file**

    `sample_id`, `pd_l1_status`

    PD-L1 status must be Positive, Negative, or Unknown.

    Upload actual sample-matched research data to begin.
    """)
