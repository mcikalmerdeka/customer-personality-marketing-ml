"""Score one customer and explain the assigned segment."""

from __future__ import annotations

from typing import Any, Dict

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from segmentation.analytics import (
    compare_to_population,
    segment_table,
    spending_mix,
    top_spending_products,
)
from segmentation.schema import (
    CAMPAIGN_COLUMNS,
    ORDINAL_CATEGORIES,
    PURCHASE_COLUMNS,
    REFERENCE_YEAR,
    SPENDING_COLUMNS,
)
from segmentation.ui import (
    comparison_chart,
    fmt_currency,
    fmt_int,
    segment_scatter,
    spending_products_chart,
)

RESULT_KEY = "predict_result"

SPENDING_LABELS = {
    "MntCoke": "Coke products",
    "MntFruits": "Fruit",
    "MntMeatProducts": "Meat",
    "MntFishProducts": "Fish",
    "MntSweetProducts": "Sweets",
    "MntGoldProds": "Gold",
}
PURCHASE_LABELS = {
    "NumDealsPurchases": "Deals",
    "NumWebPurchases": "Web",
    "NumCatalogPurchases": "Catalog",
    "NumStorePurchases": "Store",
}


def _median_row(frame: pd.DataFrame) -> pd.Series:
    """Numeric medians plus the most common category for the form defaults."""
    row = frame.select_dtypes(include=[np.number]).median()
    for column in ("Education", "Marital_Status"):
        if column in frame.columns:
            mode = frame[column].mode()
            row[column] = mode.iloc[0] if not mode.empty else ""
    return row


def _profiles(scored: pd.DataFrame, interpretations: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    base = _median_row(scored)
    profiles: Dict[str, Dict[str, Any]] = {"Median customer": _to_widgets(base, scored)}

    for cluster, info in interpretations["clusters"].items():
        name = info["name"]
        subset = scored.loc[scored["Cluster"] == int(cluster)]
        profiles[name] = _to_widgets(_median_row(subset), scored)

    return profiles


def _to_widgets(row: pd.Series, scored: pd.DataFrame) -> Dict[str, Any]:
    values: Dict[str, Any] = {
        "age": int(round(REFERENCE_YEAR - row["Year_Birth"])),
        "education": str(row["Education"]),
        "marital": str(row["Marital_Status"]),
        "income": float(row["Income"]),
        "kidhome": int(round(row["Kidhome"])),
        "teenhome": int(round(row["Teenhome"])),
        "membership": int(round(row["Membership_Duration"])),
        "recency": int(round(row["Recency"])),
        "web_visits": int(round(row["NumWebVisitsMonth"])),
        "complain": bool(round(row["Complain"])),
    }
    for column in CAMPAIGN_COLUMNS:
        key = f"cmp{column[-1]}"
        values[key] = bool(round(row[column]))
    for column in SPENDING_COLUMNS:
        values[f"spend_{column}"] = float(row[column])
    for column in PURCHASE_COLUMNS:
        values[f"buy_{column}"] = int(round(row[column]))
    return values


def _ensure_state(profiles: Dict[str, Dict[str, Any]]) -> None:
    st.session_state.setdefault("profile_choice", "Median customer")
    choice = st.session_state["profile_choice"]
    if st.session_state.get("_loaded_profile") != choice:
        for key, value in profiles[choice].items():
            st.session_state[key] = value
        st.session_state["_loaded_profile"] = choice


def _bounds(scored: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    columns = {
        "age": "Age",
        "income": "Income",
        "recency": "Recency",
        "web_visits": "NumWebVisitsMonth",
    }
    columns.update({f"spend_{c}": c for c in SPENDING_COLUMNS})
    columns.update({f"buy_{c}": c for c in PURCHASE_COLUMNS})

    result = {}
    for key, column in columns.items():
        series = pd.to_numeric(scored[column], errors="coerce").dropna()
        result[key] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
        }
    return result


def _render_result(
    scored: pd.DataFrame,
    interpretations: Dict[str, Any],
    result: Dict[str, Any],
) -> None:
    row = result["row"]
    cluster = int(row["Cluster"])
    info = interpretations["clusters"].get(cluster) or interpretations[
        "clusters"
    ].get(str(cluster))
    table = segment_table(scored, interpretations)
    summary = table.loc[table["Cluster"] == cluster].iloc[0]
    segment = scored.loc[scored["Cluster"] == cluster]

    st.markdown("### Assigned segment")
    with st.container(horizontal=True):
        st.metric("Segment", info["name"], f"{summary['Share (%)']:.1f}%", border=True)
        st.metric(
            "Income",
            fmt_currency(summary["Income (mean)"]),
            "segment average",
            border=True,
        )
        st.metric(
            "CVR",
            f"{summary['CVR (mean)']:.2f}",
            "segment average",
            border=True,
        )
        st.metric(
            "Campaigns accepted",
            f"{summary['Campaigns accepted (mean)']:.1f}",
            "segment average",
            border=True,
        )

    st.markdown(info["description"])

    st.subheader("How this customer compares")
    comparison = compare_to_population(scored, row, cluster)
    st.dataframe(
        comparison,
        hide_index=True,
        column_config={
            "Customer": st.column_config.NumberColumn(format="%.2f"),
            "Segment average": st.column_config.NumberColumn(format="%.2f"),
            "Population average": st.column_config.NumberColumn(format="%.2f"),
        },
    )

    left, right = st.columns([1.6, 1], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**Position in the segment map**")
            point = pd.DataFrame(
                {"PC 1": [row["PC 1"]], "PC 2": [row["PC 2"]]}
            )
            star = (
                alt.Chart(point)
                .mark_point(shape="star", size=340, color="#B91C1C", filled=True)
                .encode(
                    x="PC 1:Q",
                    y="PC 2:Q",
                    tooltip=[
                        alt.Tooltip("PC 1:Q", title="PC 1", format=".2f"),
                        alt.Tooltip("PC 2:Q", title="PC 2", format=".2f"),
                    ],
                )
            )
            st.altair_chart(
                segment_scatter(scored, interpretations) + star,
                width="stretch",
            )
            st.caption("The red star is this customer.")
    with right:
        with st.container(border=True):
            st.markdown("**Where the money goes**")
            products = top_spending_products(row)
            st.altair_chart(
                spending_products_chart(products), width="stretch"
            )
            st.caption(
                f"Segment spending average: "
                f"{fmt_currency(summary['Spending (mean)'])}"
            )

    with st.expander("Recommendations for this segment"):
        for title, description in info["recommendations"].items():
            st.markdown(f"**{title}**")
            st.markdown(description)

    with st.expander("Segment distribution comparison"):
        metric = st.selectbox(
            "Metric",
            ["Income", "Total_Spending", "CVR", "NumWebVisitsMonth"],
            key="predict_metric",
        )
        st.altair_chart(
            comparison_chart(comparison, metric.replace("_", " ")),
            width="stretch",
        )


def render_predict_tab(
    pipeline: Any,
    scored: pd.DataFrame,
    interpretations: Dict[str, Any],
) -> None:
    profiles = _profiles(scored, interpretations)
    _ensure_state(profiles)
    bounds = _bounds(scored)

    st.markdown(
        "Score one customer from their demographics, campaign history, and "
        "purchases. The form starts from a real segment profile; change any "
        "field to see how the assignment moves."
    )

    st.selectbox(
        "Starting point",
        options=list(profiles),
        key="profile_choice",
        help="Pre-fills the form with the median customer from a segment.",
    )

    marital_options = sorted(scored["Marital_Status"].dropna().unique().tolist())

    with st.form("predict_form", border=True):
        left, mid, right = st.columns(3, gap="large")

        with left:
            st.markdown("**Demographics**")
            age = st.number_input(
                "Age",
                min_value=18,
                max_value=100,
                step=1,
                key="age",
                help="Converted internally to a birth year.",
            )
            education = st.selectbox(
                "Education",
                ORDINAL_CATEGORIES["Education"],
                key="education",
            )
            marital = st.selectbox("Marital status", marital_options, key="marital")
            income = st.number_input(
                "Annual income (IDR)",
                min_value=0.0,
                max_value=max(200_000_000.0, bounds["income"]["max"]),
                step=1_000_000.0,
                format="%.0f",
                key="income",
            )
            kidhome = st.number_input(
                "Small children at home", min_value=0, max_value=5, step=1, key="kidhome"
            )
            teenhome = st.number_input(
                "Teenagers at home", min_value=0, max_value=5, step=1, key="teenhome"
            )
            membership = st.number_input(
                "Years as a member",
                min_value=0,
                max_value=25,
                step=1,
                key="membership",
            )

        with mid:
            st.markdown("**Engagement**")
            recency = st.number_input(
                "Days since last purchase",
                min_value=0,
                max_value=120,
                step=1,
                key="recency",
            )
            web_visits = st.number_input(
                "Web visits per month",
                min_value=0,
                max_value=40,
                step=1,
                key="web_visits",
            )
            complain = st.checkbox("Complained in the last 2 years", key="complain")

            st.markdown("**Campaigns accepted**")
            campaign_values = {}
            campaign_columns = st.columns(5)
            for column, name in zip(campaign_columns, CAMPAIGN_COLUMNS):
                with column:
                    campaign_values[name] = st.checkbox(
                        name.replace("AcceptedCmp", "Cmp"), key=f"cmp{name[-1]}"
                    )

        with right:
            st.markdown("**Spending (last 2 years)**")
            spending_values = {}
            for column in SPENDING_COLUMNS:
                spending_values[column] = st.number_input(
                    SPENDING_LABELS[column],
                    min_value=0.0,
                    max_value=max(5_000_000.0, bounds[f"spend_{column}"]["max"]),
                    step=10_000.0,
                    format="%.0f",
                    key=f"spend_{column}",
                )

        with st.expander("Purchase channels (last 2 years)", expanded=False):
            purchase_values = {}
            purchase_columns = st.columns(4)
            for container, name in zip(purchase_columns, PURCHASE_COLUMNS):
                with container:
                    purchase_values[name] = st.number_input(
                        PURCHASE_LABELS[name],
                        min_value=0,
                        max_value=50,
                        step=1,
                        key=f"buy_{name}",
                    )

        submitted = st.form_submit_button(
            "Assign segment",
            type="primary",
            icon=":material/person_search:",
        )

    if submitted:
        raw = pd.DataFrame(
            [
                {
                    "Year_Birth": REFERENCE_YEAR - int(age),
                    "Education": education,
                    "Marital_Status": marital,
                    "Income": float(income),
                    "Kidhome": int(kidhome),
                    "Teenhome": int(teenhome),
                    "Dt_Customer": pd.Timestamp(
                        year=REFERENCE_YEAR - int(membership), month=1, day=1
                    ),
                    "Recency": int(recency),
                    "NumWebVisitsMonth": int(web_visits),
                    "Complain": int(complain),
                    **{
                        column: int(value)
                        for column, value in campaign_values.items()
                    },
                    **spending_values,
                    **purchase_values,
                }
            ]
        )
        try:
            scored_row = pipeline.score_frame(raw).iloc[0]
        except Exception as exc:  # surface the real reason instead of a blank page
            st.error(f"Could not score this customer: {exc}")
        else:
            st.session_state[RESULT_KEY] = {"row": scored_row}

    result = st.session_state.get(RESULT_KEY)
    if result is None:
        st.caption("Submit the form to assign a segment.")
        return

    _render_result(scored, interpretations, result)
