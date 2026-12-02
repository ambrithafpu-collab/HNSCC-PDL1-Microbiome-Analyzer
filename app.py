import streamlit as st
import pandas as pd
import numpy as np

from abundance_analysis import analyse_fusobacterium
from visualization import build_visualizations
from statistical_analysis import run_statistical_analysis
from confounder_adjusted_analysis import run_adjusted_model


st.set_page_config(
    page_title="HNSCC PD-L1 Microbiome Analyzer",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 HNSCC PD-L1 Microbiome Analyzer")
st.markdown(
    """
    ### Fusobacterium and PD-L1 Association Analysis

    Explore sample-matched microbiome and clinical data while keeping
    PD-L1 immunohistochemistry (IHC), CPS, TPS, and mRNA measurements distinct.
    """
)

st.info(
    "Upload real, sample-matched research data. The application does not fabricate "
    "patient records or infer missing Fusobacterium measurements."
)

# ---------------------------------------------------------------------
# Sidebar settings
# ---------------------------------------------------------------------
st.sidebar.header("Research settings")
abundance_choice = st.sidebar.selectbox(
    "Microbiome abundance format",
    ["Relative abundance", "Raw sequencing counts"],
)
abundance_type = (
    "relative_abundance"
    if abundance_choice == "Relative abundance"
    else "raw_counts"
)

absence_means_zero = st.sidebar.checkbox(
    "Treat a missing Fusobacterium row as zero",
    value=False,
    help=(
        "Enable this ONLY if your uploaded microbiome table is a complete feature "
        "table and omitted taxa genuinely represent zero abundance. Leave unchecked "
        "for sparse/filtered long-format tables."
    ),
)

st.sidebar.caption(
    "Relative abundance is compositional and is not an absolute bacterial load."
)

# ---------------------------------------------------------------------
# Expected data format
# ---------------------------------------------------------------------
with st.expander("Required CSV formats and example columns", expanded=True):
    st.markdown(
        """
        **Microbiome CSV — long format**

        | sample_id | taxon | abundance |
        |---|---|---:|
        | S001 | Fusobacterium nucleatum | 0.12 |
        | S001 | Streptococcus | 0.30 |
        | S002 | Fusobacterium nucleatum | 0.04 |

        **Clinical CSV — one row per sample**

        | sample_id | pd_l1_measurement_type | pd_l1_value |
        |---|---|---|
        | S001 | ihc_status | Positive |
        | S002 | ihc_status | Negative |
        | S003 | cps | 25 |

        Allowed measurement types: `ihc_status`, `cps`, `tps`, `mrna_expression`.

        For IHC, use consistent category labels such as `Positive` and `Negative`.
        For CPS, TPS, and mRNA, provide numeric values. Do not combine different
        PD-L1 measurement types in one column or treat them as interchangeable.
        """
    )

# ---------------------------------------------------------------------
# Upload datasets
# ---------------------------------------------------------------------
st.header("1. Upload research datasets")
microbiome_file = st.file_uploader(
    "Upload microbiome abundance CSV",
    type=["csv"],
    key="microbiome_upload",
)
clinical_file = st.file_uploader(
    "Upload clinical metadata CSV",
    type=["csv"],
    key="clinical_upload",
)

if not (microbiome_file and clinical_file):
    st.markdown(
        """
        Upload both files to begin. The analysis requires exact sample-ID matching.
        Samples that cannot be matched are reported rather than silently paired.
        """
    )
    st.stop()

try:
    microbiome = pd.read_csv(microbiome_file)
    clinical = pd.read_csv(clinical_file)
except Exception as exc:
    st.error(f"Could not read one of the CSV files: {exc}")
    st.stop()

# ---------------------------------------------------------------------
# Basic validation
# ---------------------------------------------------------------------
st.subheader("Dataset preview")
left, right = st.columns(2)
with left:
    st.write("Microbiome data")
    st.dataframe(microbiome.head(10), use_container_width=True)
with right:
    st.write("Clinical metadata")
    st.dataframe(clinical.head(10), use_container_width=True)

required_microbiome = {"sample_id", "taxon", "abundance"}
required_clinical = {
    "sample_id",
    "pd_l1_measurement_type",
    "pd_l1_value",
}

missing_micro = required_microbiome - set(microbiome.columns)
missing_clin = required_clinical - set(clinical.columns)

if missing_micro:
    st.error(f"Microbiome CSV is missing columns: {sorted(missing_micro)}")
    st.stop()
if missing_clin:
    st.error(f"Clinical CSV is missing columns: {sorted(missing_clin)}")
    st.stop()

microbiome = microbiome.copy()
clinical = clinical.copy()

microbiome["sample_id"] = microbiome["sample_id"].astype("string").str.strip()
microbiome["taxon"] = microbiome["taxon"].astype("string").str.strip()
clinical["sample_id"] = clinical["sample_id"].astype("string").str.strip()
clinical["pd_l1_measurement_type"] = (
    clinical["pd_l1_measurement_type"].astype("string").str.strip().str.lower()
)

if microbiome[["sample_id", "taxon"]].isna().any().any():
    st.error("Microbiome data contains missing sample IDs or taxon names.")
    st.stop()
if clinical["sample_id"].isna().any():
    st.error("Clinical metadata contains missing sample IDs.")
    st.stop()
if clinical["sample_id"].duplicated().any():
    st.error("Clinical metadata must contain only one row per sample_id.")
    st.stop()
if microbiome.duplicated(["sample_id", "taxon"]).any():
    st.error(
        "Duplicate sample_id/taxon pairs found. Aggregate or resolve these rows "
        "before analysis so that duplicate features are not counted twice."
    )
    st.stop()

microbiome["abundance"] = pd.to_numeric(microbiome["abundance"], errors="coerce")
if microbiome["abundance"].isna().any():
    st.error("Abundance contains missing or non-numeric values.")
    st.stop()
if (microbiome["abundance"] < 0).any():
    st.error("Abundance values cannot be negative.")
    st.stop()

allowed_types = {"ihc_status", "cps", "tps", "mrna_expression"}
observed_types = set(clinical["pd_l1_measurement_type"].dropna().astype(str))
invalid_types = observed_types - allowed_types
if invalid_types:
    st.error(
        f"Unsupported PD-L1 measurement types: {sorted(invalid_types)}. "
        f"Use: {sorted(allowed_types)}."
    )
    st.stop()
if clinical["pd_l1_measurement_type"].isna().any():
    st.error("Clinical metadata contains missing PD-L1 measurement types.")
    st.stop()

# Validate measurement values by type.
for measurement_type in observed_types:
    mask = clinical["pd_l1_measurement_type"] == measurement_type
    if measurement_type == "ihc_status":
        values = clinical.loc[mask, "pd_l1_value"].astype("string").str.strip()
        if values.isna().any() or (values == "").any():
            st.error("IHC status values cannot be blank.")
            st.stop()
    else:
        numeric_values = pd.to_numeric(
            clinical.loc[mask, "pd_l1_value"], errors="coerce"
        )
        if numeric_values.isna().any():
            st.error(
                f"PD-L1 {measurement_type.upper()} values must be numeric "
                "and cannot be blank."
            )
            st.stop()
        if measurement_type in {"cps", "tps"} and (numeric_values < 0).any():
            st.error(f"PD-L1 {measurement_type.upper()} values cannot be negative.")
            st.stop()

# Warn about count/relative abundance interpretation.
if abundance_type == "raw_counts":
    non_integer = not np.allclose(
        microbiome["abundance"].to_numpy(),
        np.round(microbiome["abundance"].to_numpy()),
    )
    if non_integer:
        st.warning(
            "You selected raw counts, but some abundance values are not integers. "
            "Confirm that this file contains raw sequencing counts."
        )

# ---------------------------------------------------------------------
# Run analysis
# ---------------------------------------------------------------------
st.header("2. Run Fusobacterium analysis")
try:
    results = analyse_fusobacterium(
        microbiome=microbiome,
        clinical=clinical,
        abundance_type=abundance_type,
        absence_means_zero=absence_means_zero,
    )
except Exception as exc:
    st.error(f"Analysis could not be completed: {exc}")
    st.stop()

sample_level = results["sample_level"]
metadata = results["metadata"]

# Cohort overview
st.subheader("Cohort overview")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Matched samples", metadata["matched_sample_count"])
m2.metric("Samples with Fusobacterium row", int(sample_level["fusobacterium_recorded"].sum()))
m3.metric(
    "Samples without Fusobacterium row",
    len(metadata["matched_samples_without_fusobacterium_row"]),
)
m4.metric("PD-L1 measurement types", sample_level["pd_l1_measurement_type"].nunique())

st.caption(metadata["abundance_label"])
st.warning(metadata["warning"])
st.info(metadata["prevalence_denominator_note"])

with st.expander("Sample matching and data-quality report"):
    st.write(
        "Matched clinical samples without a Fusobacterium row:",
        metadata["matched_samples_without_fusobacterium_row"],
    )
    st.write(
        "Microbiome sample IDs without clinical records:",
        metadata["unmatched_microbiome_sample_ids"],
    )
    st.write(
        "Clinical sample IDs without microbiome records:",
        metadata["unmatched_clinical_sample_ids"],
    )
    st.write("Explicit zero-abundance sample IDs:", metadata["explicit_zero_sample_ids"])

# Show sample-level data
with st.expander("Matched sample-level analysis table"):
    st.dataframe(sample_level, use_container_width=True)

# ---------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------
st.header("3. Interactive visualizations")
try:
    figures = build_visualizations(results)
except Exception as exc:
    st.error(f"Could not create visualizations: {exc}")
    figures = {}

fig = figures.get("abundance_distribution")
if fig is not None:
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info(
        "No PD-L1 IHC samples with reported Fusobacterium abundance are available "
        "for the categorical abundance plot."
    )

fig = figures.get("prevalence")
if fig is not None:
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("A prevalence chart is available only when IHC groups are present.")

for key, label in [
    ("cps_scatter", "PD-L1 CPS"),
    ("tps_scatter", "PD-L1 TPS"),
    ("mrna_expression_scatter", "PD-L1 mRNA expression"),
]:
    fig = figures.get(key)
    if fig is not None:
        st.subheader(f"Fusobacterium abundance vs {label}")
        st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------
# Descriptive statistics and exploratory tests
# ---------------------------------------------------------------------
st.header("4. Descriptive and exploratory statistical analysis")
st.subheader("Group-wise abundance summary")
group_summary = results["group_summary"]
if group_summary.empty:
    st.info("No group-wise summary could be calculated from the uploaded data.")
else:
    st.dataframe(group_summary, use_container_width=True)

st.subheader("Fusobacterium prevalence")
prevalence_summary = results["prevalence_summary"]
if prevalence_summary.empty:
    st.info("No IHC prevalence summary is available.")
else:
    st.dataframe(prevalence_summary, use_container_width=True)

st.subheader("Exploratory statistical tests")
try:
    statistical_results = run_statistical_analysis(results)
    test_summary = statistical_results["test_results"]
    if test_summary.empty:
        st.info("There are not enough eligible observations to run the tests.")
    else:
        st.dataframe(test_summary, use_container_width=True)

    with st.expander("Statistical interpretation notes"):
        for note in statistical_results["interpretation_notes"]:
            st.markdown(f"- {note}")
except Exception as exc:
    statistical_results = None
    st.warning(f"Exploratory statistical analysis was not available: {exc}")

# ---------------------------------------------------------------------
# Optional adjusted model
# ---------------------------------------------------------------------
st.header("5. Optional confounder-adjusted model")
st.markdown(
    """
    Select this only when the corresponding clinical covariates are present,
    correctly coded, and justified by the study design. The model uses complete
    cases; it does not impute missing covariates.
    """
)

measurement_options = sorted(observed_types)
selected_measurement = st.selectbox(
    "PD-L1 measurement for adjusted model",
    measurement_options,
)

available_covariates = [
    col for col in clinical.columns
    if col not in {
        "sample_id",
        "pd_l1_measurement_type",
        "pd_l1_value",
    }
]

continuous_covariates = st.multiselect(
    "Continuous confounders (for example, age)",
    available_covariates,
)
categorical_covariates = st.multiselect(
    "Categorical confounders (for example, smoking status or tumour stage)",
    [c for c in available_covariates if c not in continuous_covariates],
)

positive_label = None
if selected_measurement == "ihc_status":
    ihc_labels = sorted(
        clinical.loc[
            clinical["pd_l1_measurement_type"] == "ihc_status",
            "pd_l1_value",
        ].astype("string").str.strip().dropna().unique().tolist()
    )
    if len(ihc_labels) == 2:
        positive_label = st.selectbox(
            "Which IHC category represents PD-L1 positive?",
            ihc_labels,
        )
    else:
        st.warning(
            "Adjusted binary IHC logistic regression requires exactly two observed "
            "IHC categories. The uploaded data currently has: "
            f"{ihc_labels}"
        )

if st.button("Fit adjusted model"):
    if selected_measurement == "ihc_status" and positive_label is None:
        st.error("Cannot fit the IHC model until exactly two IHC categories are available.")
    else:
        try:
            adjusted = run_adjusted_model(
                results=results,
                measurement_type=selected_measurement,
                positive_label=positive_label,
                continuous_covariates=continuous_covariates,
                categorical_covariates=categorical_covariates,
            )
            st.subheader("Adjusted model summary")
            st.json(adjusted["summary"])
            st.subheader("Model coefficients")
            st.dataframe(adjusted["coefficients"], use_container_width=True)
            with st.expander("Model diagnostics and cautions"):
                st.json(adjusted["diagnostics"])
            with st.expander("Statsmodels model summary"):
                st.text(adjusted["statsmodels_summary"])

            st.download_button(
                "Download adjusted model coefficients",
                adjusted["coefficients"].to_csv(index=False),
                file_name="adjusted_model_coefficients.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Adjusted model could not be fitted: {exc}")

# ---------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------
st.header("6. Export results")
st.download_button(
    "Download matched sample-level data",
    sample_level.to_csv(index=False),
    file_name="fusobacterium_pd_l1_sample_level.csv",
    mime="text/csv",
)

st.download_button(
    "Download group abundance summary",
    group_summary.to_csv(index=False),
    file_name="fusobacterium_group_summary.csv",
    mime="text/csv",
)

st.download_button(
    "Download prevalence summary",
    prevalence_summary.to_csv(index=False),
    file_name="fusobacterium_prevalence_summary.csv",
    mime="text/csv",
)

if statistical_results is not None and not statistical_results["test_results"].empty:
    st.download_button(
        "Download exploratory statistical tests",
        statistical_results["test_results"].to_csv(index=False),
        file_name="fusobacterium_statistical_tests.csv",
        mime="text/csv",
    )

st.caption(
    "Research-use prototype. Verify data provenance, sample matching, assay definitions, "
    "sequencing methods, and statistical assumptions before interpreting or publishing results."
)
