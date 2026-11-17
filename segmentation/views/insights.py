"""Model and dataset insights view."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import streamlit as st

from segmentation.analytics import correlation_matrix
from segmentation.schema import SUMMARY_NUMERIC_COLUMNS
from segmentation.ui import (
    cluster_selection_chart,
    correlation_heatmap,
    distribution_chart,
    variance_chart,
)


def render_insights_tab(
    scored: pd.DataFrame,
    pca: Any,
    interpretations: Dict[str, Any],
    quality: Dict[str, Any],
    variance: pd.DataFrame,
    selection: pd.DataFrame,
) -> None:
    st.markdown(
        "How the segmentation was validated, how much information the PCA "
        "kept, and where the segments differ most."
    )

    with st.container(horizontal=True):
        st.metric(
            "Silhouette",
            f"{quality['silhouette']:.3f}",
            help="Higher is better; -1 to 1.",
            border=True,
        )
        st.metric(
            "Calinski-Harabasz",
            f"{quality['calinski_harabasz']:,.0f}",
            help="Higher is better.",
            border=True,
        )
        st.metric(
            "Davies-Bouldin",
            f"{quality['davies_bouldin']:.3f}",
            help="Lower is better.",
            border=True,
        )
        st.metric(
            "PCA components",
            str(len(variance)),
            f"{variance['cumulative_ratio'].iloc[-1]:.1%} variance",
            border=True,
        )

    left, right = st.columns([1.1, 1], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("**Explained variance**")
            st.altair_chart(variance_chart(variance), width="stretch")
            st.caption(
                f"The model keeps {len(variance)} components, retaining at "
                f"least {pca.explained_variance_ratio_.sum():.1%} of variance."
            )

    with right:
        with st.container(border=True):
            st.markdown("**Choosing k**")
            st.altair_chart(
                cluster_selection_chart(selection, len(scored["Cluster"].unique())),
                width="stretch",
            )
            st.caption(
                "Silhouette peaks at k=2, but k=4 is the elbow and keeps the "
                "four actionable business segments. The dashed line marks k=4."
            )

    st.subheader("Feature behaviour by segment")
    metric = st.segmented_control(
        "Feature",
        SUMMARY_NUMERIC_COLUMNS,
        default="Income",
    )
    if metric:
        with st.container(border=True):
            st.altair_chart(
                distribution_chart(scored, metric, interpretations),
                width="stretch",
            )
            st.caption(
                "Overlaid histograms; overlapping bins are a sign that a "
                "segment is not cleanly separated on this single metric."
            )

    st.subheader("Correlation structure")
    with st.container(border=True):
        st.altair_chart(
            correlation_heatmap(correlation_matrix(scored)), width="stretch"
        )
        st.caption(
            "Spearman correlation across the metrics used in the segment "
            "narrative. Correlation is not causation."
        )

    with st.expander("Rows per segment"):
        st.dataframe(
            scored["Cluster"]
            .value_counts()
            .sort_index()
            .rename("Customers")
            .reset_index()
            .rename(columns={"index": "Cluster"}),
            hide_index=True,
        )
