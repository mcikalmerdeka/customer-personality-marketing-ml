"""About, model card, and data dictionary view."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from segmentation.config import MODEL_BUNDLE_PATH
from segmentation.schema import (
    N_CLUSTERS,
    PCA_VARIANCE,
)
from utils.feature_definitions import get_feature_definitions

INDIRECT_FEATURES = {"Year_Birth", "Dt_Customer"}
EXCLUDED_FEATURES = {
    "ID",
    "Z_CostContact",
    "Z_Revenue",
    "Response",
}


def _feature_table() -> pd.DataFrame:
    rows = []
    for name, meta in get_feature_definitions().items():
        if name in EXCLUDED_FEATURES:
            status = "No"
        elif name in INDIRECT_FEATURES:
            status = "Indirect"
        else:
            status = "Yes"

        rows.append(
            {
                "Feature": name,
                "Description": meta["description"],
                "Type": f"{meta['data_type']} · {meta['specific_type']}",
                "Used by model": status,
            }
        )

    engineered = [
        ("Age", "Reference year minus Year_Birth", "Numerical · Continuous"),
        ("Age_Group", "Young / Middle / Senior adult bucket", "Categorical · Ordinal"),
        ("Num_Child", "Kidhome plus Teenhome", "Numerical · Discrete"),
        (
            "Membership_Duration",
            "Years since Dt_Customer",
            "Numerical · Discrete",
        ),
        (
            "Total_Acc_Camp",
            "Accepted campaigns 1-5",
            "Numerical · Discrete",
        ),
        ("Total_Spending", "Sum of product spend", "Numerical · Continuous"),
        (
            "Total_Purchases",
            "Sum of purchase channels",
            "Numerical · Discrete",
        ),
        ("CVR", "Purchases divided by monthly web visits", "Numerical · Continuous"),
    ]
    for name, description, kind in engineered:
        rows.append(
            {
                "Feature": name,
                "Description": description,
                "Type": kind,
                "Used by model": "Yes (engineered)",
            }
        )

    return pd.DataFrame(rows)


def render_about_tab(scored: pd.DataFrame, training: pd.DataFrame) -> None:
    st.markdown(
        "A product-selling company wanted to stop blasting the same campaign "
        "at every customer. This app groups customers by income, browsing, "
        "campaign response, spending, and conversion, then scores new customers "
        "into the resulting segments."
    )

    st.markdown("**Problem statements**")
    st.markdown(
        "1. How can customers be grouped into meaningful segments from their "
        "characteristics and behaviour?\n"
        "2. How should campaigns differ by segment to improve response and "
        "conversion?"
    )

    with st.container(border=True):
        st.markdown("**Model card**")
        st.markdown(
            f"- **Algorithm** · K-means clustering (k={N_CLUSTERS})\n"
            f"- **Input space** · PCA retaining {PCA_VARIANCE:.0%} variance\n"
            f"- **Training base** · {len(scored):,} customers after IQR "
            f"outlier filtering (from {len(training):,} raw rows)\n"
            f"- **Features** · raw demographics, campaign history, spending, "
            f"purchase channels, plus 8 engineered behavioural features\n"
            f"- **Artifact** · `{MODEL_BUNDLE_PATH.relative_to(MODEL_BUNDLE_PATH.parents[2])}`\n"
            f"- **Reference year** · 2026 for Age and membership duration"
        )

    st.subheader("How the pipeline works")
    st.markdown(
        "1. **Clean** · parse `Dt_Customer`, impute missing income with the "
        "training median, drop constants and the campaign response column.\n"
        "2. **Engineer** · Age, Age_Group, Num_Child, Membership_Duration, "
        "Total_Acc_Camp, Total_Spending, Total_Purchases, CVR.\n"
        "3. **Encode** · ordinal Education/Age_Group, one-hot Marital_Status.\n"
        "4. **Scale** · log1p + standardize skewed spend, min-max counts, "
        "standardize income/age/recency/membership.\n"
        "5. **Reduce** · PCA at 85% explained variance.\n"
        "6. **Cluster** · K-means with k=4, chosen at the inertia elbow."
    )

    st.subheader("Data dictionary")
    st.caption(
        "Year_Birth and Dt_Customer are used indirectly through Age and "
        "Membership_Duration. ID, the Z_* constants, and Response are not part "
        "of the clustering model."
    )
    st.dataframe(
        _feature_table(),
        hide_index=True,
        column_config={
            "Description": st.column_config.TextColumn(width="large"),
            "Used by model": st.column_config.TextColumn(width="small"),
        },
    )

    with st.expander("Training data preview"):
        st.dataframe(training.head(10), hide_index=True)

    st.subheader("Limitations")
    st.markdown(
        "- Segmentation is descriptive. It finds structure, not causal effects; "
        "campaign lift still needs experiments.\n"
        "- The model was fitted on one company's historical customers. Re-fit "
        "before applying it to a different market or product mix.\n"
        "- K-means assumes roughly spherical clusters and uses every feature. "
        "High-spend and high-browse behaviour can overlap between segments.\n"
        "- The silhouette score is modest (~0.16). The segments are useful for "
        "targeting, but the boundaries are not hard truths.\n"
        "- Spending and income are in IDR and reflect the source data; update "
        "the reference year when retraining."
    )

    st.subheader("Author")
    st.markdown(
        "Developed by **Muhammad Cikal Merdeka** · Data Analyst / Data Scientist\n\n"
        "[GitHub](https://github.com/mcikalmerdeka) · "
        "[LinkedIn](https://www.linkedin.com/in/mcikalmerdeka)"
    )

    st.caption(
        "Light and dark themes are available from the app menu "
        "(⋮ → Settings → Theme)."
    )
