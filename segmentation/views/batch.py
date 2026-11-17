"""Batch scoring view."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import streamlit as st

from segmentation.analytics import segment_distribution, segment_table
from segmentation.config import BATCH_EXAMPLE_PATH
from segmentation.schema import REQUIRED_INPUT_COLUMNS
from segmentation.ui import (
    fmt_currency,
    fmt_int,
    segment_share_chart,
)


def _drop_unnamed(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove index columns produced by ``to_csv(index=True)`` exports."""
    return frame.loc[
        :, [c for c in frame.columns if not str(c).startswith("Unnamed:")]
    ]


def _render_results(
    raw: pd.DataFrame,
    scored: pd.DataFrame,
    interpretations: Dict[str, Any],
) -> None:
    results = raw.loc[scored.index].copy()
    results.insert(0, "Source row", scored.index + 1)
    results["Cluster"] = scored["Cluster"].to_numpy()
    results["Segment"] = scored["Cluster"].astype(int).map(
        lambda value: interpretations["clusters"][value]["name"]
    )

    table = segment_table(scored, interpretations)

    with st.container(horizontal=True):
        st.metric("Rows scored", fmt_int(len(results)), border=True)
        st.metric("Segments present", str(len(table)), border=True)
        largest = table.loc[table["Customers"].idxmax()]
        st.metric(
            "Largest group",
            largest["Segment"],
            f"{largest['Share (%)']:.1f}%",
            border=True,
        )

    st.altair_chart(
        segment_share_chart(table, interpretations), width="stretch"
    )

    display_columns = [
        c
        for c in (
            "Source row",
            "Income",
            "NumWebVisitsMonth",
            "Total_Spending",
            "CVR",
            "Segment",
        )
        if c in results.columns
    ]
    st.dataframe(
        results[display_columns],
        hide_index=True,
        column_config={
            "Income": st.column_config.NumberColumn(format="%.0f"),
            "Total_Spending": st.column_config.NumberColumn(format="%.0f"),
            "CVR": st.column_config.NumberColumn(format="%.2f"),
        },
    )

    st.download_button(
        "Download scored customers",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="customer_segments.csv",
        mime="text/csv",
        icon=":material/download:",
    )

    with st.expander("Segment summary"):
        st.dataframe(
            table,
            hide_index=True,
            column_config={
                "Income (mean)": st.column_config.NumberColumn(format="%.0f"),
                "Spending (mean)": st.column_config.NumberColumn(format="%.0f"),
                "Share (%)": st.column_config.NumberColumn(format="%.2f"),
            },
        )


def render_batch_tab(
    pipeline: Any,
    scored_reference: pd.DataFrame,
    interpretations: Dict[str, Any],
) -> None:
    st.markdown(
        "Upload a customer CSV and assign every row to a segment. The source "
        "dataset format works as-is; ID, Z_* constants, and Response are ignored."
    )

    source = st.segmented_control(
        "Data source",
        ["Upload CSV", "Example data"],
        default="Upload CSV",
        key="batch_source",
    )

    raw = None
    if source == "Upload CSV":
        uploaded = st.file_uploader(
            "Customer CSV",
            type="csv",
            help="Needs the raw marketing campaign columns.",
        )
        if uploaded is not None:
            try:
                raw = _drop_unnamed(pd.read_csv(uploaded))
            except Exception as exc:
                st.error(f"Could not read the CSV: {exc}")
                return
    elif source == "Example data":
        if not BATCH_EXAMPLE_PATH.exists():
            st.error(f"Example file not found at {BATCH_EXAMPLE_PATH}.")
            return
        raw = _drop_unnamed(pd.read_csv(BATCH_EXAMPLE_PATH))
        st.caption(f"Using the example rows in {BATCH_EXAMPLE_PATH.name}.")

    if raw is None:
        with st.expander("Expected columns"):
            st.markdown("\n".join(f"- {c}" for c in REQUIRED_INPUT_COLUMNS))
            st.caption(
                "The source file's ID, Z_CostContact, Z_Revenue, and Response "
                "columns are accepted but not used."
            )
        return

    if raw.empty:
        st.error("The uploaded file has no rows.")
        return

    missing = [c for c in REQUIRED_INPUT_COLUMNS if c not in raw.columns]
    if missing:
        st.error("Missing required columns: " + ", ".join(missing))
        return

    try:
        scored = pipeline.score_frame(raw)
    except Exception as exc:
        st.error(f"Could not score the batch: {exc}")
        return

    _render_results(raw, scored, interpretations)

    with st.expander("Segment averages for reference"):
        st.caption(
            f"Scored against the notebook's {len(scored_reference):,}-customer "
            "reference base."
        )
        st.dataframe(
            segment_distribution(scored_reference, interpretations),
            hide_index=True,
        )
        st.caption(
            "Reference averages: "
            f"income {fmt_currency(scored_reference['Income'].mean())} · "
            f"spending {fmt_currency(scored_reference['Total_Spending'].mean())} · "
            f"CVR {scored_reference['CVR'].mean():.2f}"
        )
