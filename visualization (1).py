"""
Interactive Plotly visualizations for the HNSCC PD-L1 / Fusobacterium analyzer.

Input:
    results: dictionary returned by analyse_fusobacterium() in abundance_analysis.py.

Functions return Plotly Figure objects. In Streamlit, display them with:
    st.plotly_chart(fig, use_container_width=True)
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px


ABUNDANCE_COLUMN = "fusobacterium_abundance"


def _sample_data(results: dict) -> pd.DataFrame:
    """Get and validate sample-level analysis data."""
    if not isinstance(results, dict) or "sample_level" not in results:
        raise ValueError("Pass the results dictionary returned by analyse_fusobacterium().")

    frame = results["sample_level"].copy()
    required = {
        "sample_id",
        "pd_l1_measurement_type",
        "pd_l1_value",
        ABUNDANCE_COLUMN,
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"sample_level is missing columns: {sorted(missing)}")

    frame[ABUNDANCE_COLUMN] = pd.to_numeric(frame[ABUNDANCE_COLUMN], errors="coerce")
    frame["pd_l1_measurement_type"] = (
        frame["pd_l1_measurement_type"].astype("string").str.lower()
    )
    return frame


def abundance_distribution_figure(results: dict):
    """
    Box-and-point plots of Fusobacterium abundance.
    IHC status is categorical; CPS/TPS/mRNA values are not converted into groups.
    """
    frame = _sample_data(results)
    frame = frame.dropna(subset=[ABUNDANCE_COLUMN])
    if frame.empty:
        return None

    ihc = frame[frame["pd_l1_measurement_type"] == "ihc_status"].copy()
    if ihc.empty:
        return None

    ihc["pd_l1_group"] = ihc["pd_l1_value"].astype("string")
    fig = px.box(
        ihc,
        x="pd_l1_group",
        y=ABUNDANCE_COLUMN,
        points="all",
        hover_data=["sample_id"],
        labels={
            "pd_l1_group": "PD-L1 IHC status",
            ABUNDANCE_COLUMN: "Fusobacterium abundance",
        },
        title="Fusobacterium abundance by PD-L1 IHC status",
    )
    fig.update_layout(
        template="plotly_white",
        xaxis_title="PD-L1 IHC status",
        yaxis_title="Fusobacterium abundance (input scale)",
    )
    return fig


def prevalence_figure(results: dict):
    """
    Bar chart of prevalence by IHC group, using the denominator
    explicitly calculated by abundance_analysis.py.
    """
    if not isinstance(results, dict) or "prevalence_summary" not in results:
        raise ValueError("Results do not contain prevalence_summary.")

    prevalence = results["prevalence_summary"].copy()
    required = {
        "measurement_type",
        "pd_l1_group",
        "n_with_known_detection_status",
        "n_detected",
        "prevalence_percent",
    }
    missing = required - set(prevalence.columns)
    if missing:
        raise ValueError(f"prevalence_summary is missing columns: {sorted(missing)}")

    prevalence = prevalence[prevalence["measurement_type"] == "ihc_status"].copy()
    prevalence = prevalence.dropna(subset=["prevalence_percent"])
    if prevalence.empty:
        return None

    fig = px.bar(
        prevalence,
        x="pd_l1_group",
        y="prevalence_percent",
        text="prevalence_percent",
        hover_data=["n_detected", "n_with_known_detection_status"],
        labels={
            "pd_l1_group": "PD-L1 IHC status",
            "prevalence_percent": "Fusobacterium prevalence (%)",
            "n_detected": "Detected samples",
            "n_with_known_detection_status": "Samples with known detection status",
        },
        title="Fusobacterium prevalence by PD-L1 IHC status",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(
        template="plotly_white",
        yaxis_title="Samples with Fusobacterium detected (%)",
        xaxis_title="PD-L1 IHC status",
        yaxis_range=[0, 100],
    )
    return fig


def continuous_pd_l1_scatter_figure(results: dict, measurement_type: str):
    """
    Scatter plot for a continuous PD-L1 measure (CPS, TPS, or mRNA expression).
    No arbitrary high/low cutoff is imposed.
    """
    measurement_type = str(measurement_type).strip().lower()
    allowed = {"cps", "tps", "mrna_expression"}
    if measurement_type not in allowed:
        raise ValueError(f"measurement_type must be one of {sorted(allowed)}.")

    frame = _sample_data(results)
    frame = frame[frame["pd_l1_measurement_type"] == measurement_type].copy()
    frame["pd_l1_numeric"] = pd.to_numeric(frame["pd_l1_value"], errors="coerce")
    frame = frame.dropna(subset=["pd_l1_numeric", ABUNDANCE_COLUMN])

    if frame.empty:
        return None

    x_labels = {
        "cps": "PD-L1 Combined Positive Score (CPS)",
        "tps": "PD-L1 Tumour Proportion Score (TPS)",
        "mrna_expression": "PD-L1 mRNA expression (reported scale)",
    }
    fig = px.scatter(
        frame,
        x="pd_l1_numeric",
        y=ABUNDANCE_COLUMN,
        hover_data=["sample_id"],
        labels={
            "pd_l1_numeric": x_labels[measurement_type],
            ABUNDANCE_COLUMN: "Fusobacterium abundance",
        },
        title=f"Fusobacterium abundance vs PD-L1 {measurement_type.upper()}",
    )
    fig.update_layout(
        template="plotly_white",
        xaxis_title=x_labels[measurement_type],
        yaxis_title="Fusobacterium abundance (input scale)",
    )
    return fig


def build_visualizations(results: dict) -> dict:
    """
    Build all applicable figures from one analysis result.

    Returns a dictionary whose values are Plotly figures or None when a
    particular measurement type is not present in the uploaded data.
    """
    frame = _sample_data(results)
    present_types = set(frame["pd_l1_measurement_type"].dropna().astype(str))

    figures = {
        "abundance_distribution": abundance_distribution_figure(results),
        "prevalence": prevalence_figure(results),
    }

    for measurement_type in ("cps", "tps", "mrna_expression"):
        if measurement_type in present_types:
            figures[f"{measurement_type}_scatter"] = (
                continuous_pd_l1_scatter_figure(results, measurement_type)
            )

    return figures
