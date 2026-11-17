"""Shared presentation helpers for the segmentation app."""

from __future__ import annotations

from typing import Any, Dict, List

import altair as alt
import pandas as pd

from .analytics import segment_color, segment_name
from .schema import SEGMENT_COLORS

ACCENT = "#0D9488"
INK = "#1C1917"
MUTED = "#78716C"


def segment_domain(interpretations: Dict[str, Any]) -> List[str]:
    clusters = interpretations.get("clusters", {})
    keys = sorted(int(key) for key in clusters)
    return [segment_name(interpretations, key) for key in keys]


def segment_scale(interpretations: Dict[str, Any]) -> alt.Scale:
    domain = segment_domain(interpretations)
    clusters = interpretations.get("clusters", {})
    range_ = [segment_color(int(key)) for key in sorted(clusters)]
    return alt.Scale(domain=domain, range=range_)


def with_segment_names(
    frame: pd.DataFrame, interpretations: Dict[str, Any]
) -> pd.DataFrame:
    named = frame.copy()
    named["Segment"] = named["Cluster"].astype(int).map(
        lambda value: segment_name(interpretations, value)
    )
    return named


def segment_scatter(
    frame: pd.DataFrame, interpretations: Dict[str, Any]
) -> alt.Chart:
    named = with_segment_names(frame, interpretations)
    return (
        alt.Chart(named)
        .mark_circle(size=42, opacity=0.62)
        .encode(
            x=alt.X("PC 1:Q", title="Principal component 1"),
            y=alt.Y("PC 2:Q", title="Principal component 2"),
            color=alt.Color(
                "Segment:N",
                scale=segment_scale(interpretations),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("Segment:N", title="Segment"),
                alt.Tooltip("Income:Q", title="Income", format=",.0f"),
                alt.Tooltip("Total_Spending:Q", title="Spending", format=",.0f"),
                alt.Tooltip("CVR:Q", title="CVR", format=".2f"),
            ],
        )
        .properties(height=420)
    )


def segment_share_chart(
    table: pd.DataFrame, interpretations: Dict[str, Any]
) -> alt.Chart:
    return (
        alt.Chart(table)
        .mark_bar(cornerRadius=4, opacity=0.9)
        .encode(
            x=alt.X("Segment:N", title=None, sort=segment_domain(interpretations)),
            y=alt.Y("Share (%):Q", title="Share of customers (%)"),
            color=alt.Color(
                "Segment:N",
                scale=segment_scale(interpretations),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Segment:N", title="Segment"),
                alt.Tooltip("Customers:Q", title="Customers", format=","),
                alt.Tooltip("Share (%):Q", title="Share", format=".2f"),
            ],
        )
        .properties(height=280)
    )


def profile_heatmap(
    profile: pd.DataFrame, interpretations: Dict[str, Any]
) -> alt.Chart:
    """Min-max normalized heatmap so metrics on different units compare."""
    numeric = profile.drop(
        columns=[c for c in ("count", "percentage") if c in profile.columns]
    )
    long = numeric.reset_index().melt(
        id_vars="cluster", var_name="Metric", value_name="Value"
    )
    long["Segment"] = long["cluster"].astype(int).map(
        lambda value: segment_name(interpretations, value)
    )
    long["Metric"] = long["Metric"].str.replace("_", " ", regex=False)

    minimum = long.groupby("Metric")["Value"].transform("min")
    maximum = long.groupby("Metric")["Value"].transform("max")
    span = (maximum - minimum).replace(0, 1)
    long["Normalized"] = (long["Value"] - minimum) / span

    base = alt.Chart(long).mark_rect(cornerRadius=3).encode(
        x=alt.X("Metric:N", title=None, sort=None, axis=alt.Axis(labelAngle=-30)),
        y=alt.Y(
            "Segment:N",
            title=None,
            sort=segment_domain(interpretations),
        ),
        color=alt.Color(
            "Normalized:Q",
            scale=alt.Scale(scheme="tealblues"),
            title="Normalized",
        ),
        tooltip=[
            alt.Tooltip("Segment:N", title="Segment"),
            alt.Tooltip("Metric:N", title="Metric"),
            alt.Tooltip("Value:Q", title="Value", format=",.2f"),
        ],
    )
    text = base.mark_text(fontSize=10, color=INK).encode(
        text=alt.Text("Value:Q", format=",.0f")
    )
    return (base + text).properties(height=260)


def income_spending_chart(
    frame: pd.DataFrame, interpretations: Dict[str, Any]
) -> alt.Chart:
    sample = frame.sample(min(len(frame), 900), random_state=42)
    named = with_segment_names(sample, interpretations)
    return (
        alt.Chart(named)
        .mark_circle(size=36, opacity=0.55)
        .encode(
            x=alt.X(
                "Income:Q",
                title="Annual income (IDR)",
                axis=alt.Axis(format="~s"),
            ),
            y=alt.Y(
                "Total_Spending:Q",
                title="Total spending (IDR)",
                axis=alt.Axis(format="~s"),
            ),
            color=alt.Color(
                "Segment:N",
                scale=segment_scale(interpretations),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Segment:N", title="Segment"),
                alt.Tooltip("Income:Q", title="Income", format=",.0f"),
                alt.Tooltip("Total_Spending:Q", title="Spending", format=",.0f"),
            ],
        )
        .properties(height=360)
    )


def distribution_chart(
    frame: pd.DataFrame, column: str, interpretations: Dict[str, Any]
) -> alt.Chart:
    named = with_segment_names(frame, interpretations)
    return (
        alt.Chart(named)
        .mark_bar(opacity=0.65, binSpacing=1)
        .encode(
            x=alt.X(f"{column}:Q", bin=alt.Bin(maxbins=32), title=column),
            y=alt.Y("count():Q", title="Customers", stack=None),
            color=alt.Color(
                "Segment:N",
                scale=segment_scale(interpretations),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("Segment:N", title="Segment"),
                alt.Tooltip("count():Q", title="Customers"),
            ],
        )
        .properties(height=300)
    )


def spending_mix_chart(
    frame: pd.DataFrame, interpretations: Dict[str, Any]
) -> alt.Chart:
    named = with_segment_names(frame, interpretations)
    return (
        alt.Chart(named)
        .mark_bar(cornerRadius=2)
        .encode(
            x=alt.X("Segment:N", title=None, sort=segment_domain(interpretations)),
            y=alt.Y("Spending:Q", title="Average spend (IDR)", stack="normalize"),
            color=alt.Color("Product:N", title="Product line"),
            tooltip=[
                alt.Tooltip("Segment:N", title="Segment"),
                alt.Tooltip("Product:N", title="Product"),
                alt.Tooltip("Spending:Q", title="Average", format=",.0f"),
            ],
        )
        .properties(height=320)
    )


def variance_chart(table: pd.DataFrame) -> alt.Chart:
    bars = (
        alt.Chart(table)
        .mark_bar(color=ACCENT, opacity=0.7)
        .encode(
            x=alt.X("component:O", title="Principal component"),
            y=alt.Y(
                "explained_variance_ratio:Q",
                title="Explained variance",
                axis=alt.Axis(format="%"),
            ),
            tooltip=[
                alt.Tooltip("component:O", title="Component"),
                alt.Tooltip(
                    "explained_variance_ratio:Q", title="Variance", format=".2%"
                ),
            ],
        )
    )
    line = (
        alt.Chart(table)
        .mark_line(color="#B91C1C", point=True)
        .encode(
            x=alt.X("component:O", title="Principal component"),
            y=alt.Y(
                "cumulative_ratio:Q",
                title="Cumulative variance",
                axis=alt.Axis(format="%"),
            ),
            tooltip=[
                alt.Tooltip("cumulative_ratio:Q", title="Cumulative", format=".2%")
            ],
        )
    )
    return (
        (bars + line)
        .resolve_scale(y="independent")
        .properties(height=320)
    )


def cluster_selection_chart(table: pd.DataFrame, best_k: int) -> alt.Chart:
    frame = table.reset_index()
    if "k" not in frame.columns:
        frame = frame.rename(columns={"index": "k"})
    frame["k"] = frame["k"].astype(int)

    metrics = [
        column
        for column in ("silhouette", "calinski_harabasz", "davies_bouldin")
        if column in frame.columns
    ]

    charts = []
    for metric in metrics:
        line = (
            alt.Chart(frame)
            .mark_line(point=True, color=ACCENT)
            .encode(
                x=alt.X("k:O", title="Number of clusters"),
                y=alt.Y(f"{metric}:Q", title=metric.replace("_", " ").title()),
                tooltip=[
                    alt.Tooltip("k:O", title="k"),
                    alt.Tooltip(f"{metric}:Q", title=metric, format=".3f"),
                ],
            )
        )
        rule = (
            alt.Chart(pd.DataFrame({"k": [best_k]}))
            .mark_rule(color="#B91C1C", strokeDash=[4, 4])
            .encode(x="k:O")
        )
        charts.append((line + rule).properties(height=220, width=320))

    return alt.hconcat(*charts)


def correlation_heatmap(correlation: pd.DataFrame) -> alt.Chart:
    order = correlation.columns.tolist()
    frame = (
        correlation.rename_axis("row")
        .reset_index()
        .melt(id_vars="row", var_name="column", value_name="rho")
    )
    base = alt.Chart(frame).mark_rect().encode(
        x=alt.X("column:N", title=None, sort=order),
        y=alt.Y("row:N", title=None, sort=order),
        color=alt.Color(
            "rho:Q",
            scale=alt.Scale(scheme="redblue", domain=[-1, 1], reverse=True),
            title="Spearman ρ",
        ),
        tooltip=[
            alt.Tooltip("row:N", title="Feature"),
            alt.Tooltip("column:N", title="Against"),
            alt.Tooltip("rho:Q", title="ρ", format="+.2f"),
        ],
    )
    text = base.mark_text(fontSize=10).encode(
        text=alt.Text("rho:Q", format=".2f"),
        color=alt.condition(
            "abs(datum.rho) > 0.55", alt.value("#FFFFFF"), alt.value(INK)
        ),
    )
    return (base + text).properties(height=alt.Step(40))


def comparison_chart(table: pd.DataFrame, metric: str) -> alt.Chart:
    frame = table.loc[table["Metric"] == metric]
    if frame.empty:
        raise ValueError(f"Unknown metric: {metric}")
    long = frame.melt(
        id_vars="Metric",
        value_vars=["Customer", "Segment average", "Population average"],
        var_name="Scope",
        value_name="Value",
    )
    return (
        alt.Chart(long)
        .mark_bar(cornerRadius=3)
        .encode(
            x=alt.X("Scope:N", title=None),
            y=alt.Y("Value:Q", title=metric),
            color=alt.Color(
                "Scope:N",
                scale=alt.Scale(
                    domain=["Customer", "Segment average", "Population average"],
                    range=[ACCENT, "#D97706", "#A8A29E"],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Scope:N", title="Scope"),
                alt.Tooltip("Value:Q", title="Value", format=",.2f"),
            ],
        )
        .properties(height=260)
    )


def spending_products_chart(table: pd.DataFrame) -> alt.Chart:
    return (
        alt.Chart(table)
        .mark_bar(cornerRadius=3, color=ACCENT)
        .encode(
            x=alt.X("Spending:Q", title="Spending (IDR)", axis=alt.Axis(format="~s")),
            y=alt.Y("Product:N", title=None, sort="-x"),
            tooltip=[
                alt.Tooltip("Product:N", title="Product"),
                alt.Tooltip("Spending:Q", title="Spending", format=",.0f"),
            ],
        )
        .properties(height=200)
    )


def fmt_currency(value: float) -> str:
    if abs(value) >= 1_000_000_000:
        return f"Rp {value / 1_000_000_000:.1f}B"
    if abs(value) >= 1_000_000:
        return f"Rp {value / 1_000_000:.1f}M"
    if abs(value) >= 1_000:
        return f"Rp {value / 1_000:.1f}K"
    return f"Rp {value:,.0f}"


def fmt_int(value: float) -> str:
    return f"{value:,.0f}"
