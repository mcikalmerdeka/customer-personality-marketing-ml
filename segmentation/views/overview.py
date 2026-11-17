"""Segment overview: sizes, profiles, and recommendations."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import streamlit as st

from segmentation.analytics import (
    compare_to_population,
    segment_table,
    spending_mix,
)
from segmentation.ui import (
    fmt_currency,
    fmt_int,
    income_spending_chart,
    profile_heatmap,
    segment_scatter,
    segment_share_chart,
    spending_mix_chart,
)


def _segment_cards(table: pd.DataFrame) -> None:
    columns = st.columns(len(table), gap="medium")
    for column, (_, row) in zip(columns, table.iterrows()):
        with column:
            with st.container(border=True):
                st.markdown(f"**{row['Segment']}**")
                st.metric(
                    "Customers",
                    fmt_int(row["Customers"]),
                    f"{row['Share (%)']:.1f}% of base",
                )
                st.caption(
                    f"Income {fmt_currency(row['Income (mean)'])} · "
                    f"CVR {row['CVR (mean)']:.2f}"
                )


def _recommendations(
    interpretations: Dict[str, Any], cluster: int
) -> None:
    info = interpretations["clusters"].get(cluster) or interpretations[
        "clusters"
    ].get(str(cluster))
    if not info:
        return

    st.markdown(f"### {info['name']} · {info['percentage']}")
    st.markdown(info["description"])
    st.markdown("**What to do next**")
    for title, description in info["recommendations"].items():
        st.markdown(f"**{title}**")
        st.markdown(description)


def render_overview_tab(
    scored: pd.DataFrame,
    profile: pd.DataFrame,
    interpretations: Dict[str, Any],
    quality: Dict[str, Any],
) -> None:
    table = segment_table(scored, interpretations)

    st.markdown(
        "Four behavioural segments, each with a different mix of income, "
        "browsing, campaign response, and conversion. Use the tabs to score "
        "one customer, score a file, or inspect the model."
    )

    with st.container(horizontal=True):
        st.metric("Customers segmented", fmt_int(len(scored)), border=True)
        st.metric("Segments", str(len(table)), border=True)
        st.metric(
            "Silhouette",
            f"{quality['silhouette']:.3f}",
            help="Higher is better; above 0.10 is common for behavioural data.",
            border=True,
        )
        largest = table.loc[table["Customers"].idxmax()]
        st.metric(
            "Largest segment",
            largest["Segment"],
            f"{largest['Share (%)']:.1f}%",
            border=True,
        )

    _segment_cards(table)

    selected = st.segmented_control(
        "Explore a segment",
        options=table["Segment"].tolist(),
        default=table["Segment"].iloc[0],
    )
    if selected:
        cluster = int(table.loc[table["Segment"] == selected, "Cluster"].iloc[0])
        with st.container(border=True):
            _recommendations(interpretations, cluster)

    st.subheader("Where the segments sit")
    left, right = st.columns([1.7, 1], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**PCA projection**")
            st.altair_chart(
                segment_scatter(scored, interpretations), width="stretch"
            )
            st.caption(
                "Each point is a customer. Nearby points behave similarly across "
                "income, spending, campaigns, and browsing."
            )
    with right:
        with st.container(border=True):
            st.markdown("**Segment sizes**")
            st.altair_chart(
                segment_share_chart(table, interpretations), width="stretch"
            )

    st.subheader("Segment profiles")
    with st.container(border=True):
        st.altair_chart(profile_heatmap(profile, interpretations), width="stretch")
        st.caption(
            "Values are normalized within each metric; labels show the original "
            "segment averages."
        )

    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**Income vs spending**")
            st.altair_chart(
                income_spending_chart(scored, interpretations), width="stretch"
            )
    with right:
        with st.container(border=True):
            st.markdown("**Spending mix**")
            st.altair_chart(
                spending_mix_chart(spending_mix(scored), interpretations),
                width="stretch",
            )
            st.caption("Share of average spend by product line within each segment.")

    with st.expander("Segment detail table"):
        st.dataframe(
            table,
            hide_index=True,
            column_config={
                "Income (mean)": st.column_config.NumberColumn(format="%.0f"),
                "Spending (mean)": st.column_config.NumberColumn(format="%.0f"),
                "CVR (mean)": st.column_config.NumberColumn(format="%.2f"),
                "Share (%)": st.column_config.NumberColumn(format="%.2f"),
            },
        )

    with st.expander("Comparison helper"):
        metric = st.selectbox(
            "Metric",
            ["Income", "Total_Spending", "CVR", "NumWebVisitsMonth"],
        )
        chosen = st.selectbox("Segment", table["Segment"].tolist())
        cluster = int(table.loc[table["Segment"] == chosen, "Cluster"].iloc[0])
        row = scored.loc[scored["Cluster"] == cluster].median(numeric_only=True)
        comparison = compare_to_population(scored, row, cluster)
        st.dataframe(
            comparison.loc[comparison["Metric"] == metric.replace("_", " ")],
            hide_index=True,
        )
