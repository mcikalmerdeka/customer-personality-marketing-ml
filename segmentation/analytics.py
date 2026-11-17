"""Model and dataset analytics for the segmentation app.

Pure functions with no Streamlit dependency so they stay testable and reusable
by the views, the notebook, and future reports.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from utils import evaluate_clustering, explained_variance_table, profile_clusters

from .schema import (
    SEGMENT_COLORS,
    SPENDING_COLUMNS,
    SUMMARY_NUMERIC_COLUMNS,
)


def _cluster_info(interpretations: Dict[str, Any], cluster: int) -> Dict[str, Any]:
    clusters = interpretations.get("clusters", {})
    return clusters.get(cluster) or clusters.get(str(cluster)) or {}


def segment_name(interpretations: Dict[str, Any], cluster: int) -> str:
    info = _cluster_info(interpretations, cluster)
    return info.get("name", f"Segment {cluster}")


def segment_color(cluster: int) -> str:
    return SEGMENT_COLORS.get(int(cluster), "#57534E")


def segment_table(
    scored: pd.DataFrame, interpretations: Dict[str, Any]
) -> pd.DataFrame:
    """One row per segment with size and the metrics used in the narrative."""
    rows: List[Dict[str, Any]] = []
    total = len(scored)

    for cluster in sorted(scored["Cluster"].unique()):
        subset = scored.loc[scored["Cluster"] == cluster]
        rows.append(
            {
                "Cluster": int(cluster),
                "Segment": segment_name(interpretations, int(cluster)),
                "Customers": int(len(subset)),
                "Share (%)": round(len(subset) / total * 100, 2),
                "Income (mean)": subset["Income"].mean(),
                "Web visits (mean)": subset["NumWebVisitsMonth"].mean(),
                "Campaigns accepted (mean)": subset["Total_Acc_Camp"].mean(),
                "Spending (mean)": subset["Total_Spending"].mean(),
                "Purchases (mean)": subset["Total_Purchases"].mean(),
                "CVR (mean)": subset["CVR"].mean(),
            }
        )

    return pd.DataFrame(rows)


def segment_profile(scored: pd.DataFrame) -> pd.DataFrame:
    """Focused numeric profile used by the heatmap and segment cards."""
    profile = profile_clusters(
        scored,
        scored["Cluster"],
        numeric_agg={
            "Income": "mean",
            "NumWebVisitsMonth": "mean",
            "Total_Acc_Camp": "mean",
            "Total_Spending": "mean",
            "Total_Purchases": "mean",
            "CVR": "mean",
        },
        categorical_agg=None,
        include=SUMMARY_NUMERIC_COLUMNS,
    )
    return profile.round(2)


def segment_quality(scored: pd.DataFrame) -> Dict[str, Any]:
    """Silhouette, Calinski-Harabasz, and Davies-Bouldin on the PCA space."""
    pca_columns = [column for column in scored.columns if column.startswith("PC ")]
    if len(pca_columns) < 2:
        raise ValueError("scored data must contain the PCA component columns.")
    return evaluate_clustering(scored[pca_columns], scored["Cluster"])


def variance_table(pca: Any) -> pd.DataFrame:
    table = explained_variance_table(pca)
    table["component"] = table["component"].astype(int)
    return table


def correlation_matrix(scored: pd.DataFrame) -> pd.DataFrame:
    columns = [c for c in SUMMARY_NUMERIC_COLUMNS if c in scored.columns]
    return scored[columns].corr(method="spearman")


def segment_distribution(scored: pd.DataFrame, interpretations: Dict[str, Any]) -> pd.DataFrame:
    counts = scored["Cluster"].value_counts().sort_index()
    return pd.DataFrame(
        {
            "Cluster": counts.index.astype(int),
            "Segment": [
                segment_name(interpretations, int(c)) for c in counts.index
            ],
            "Customers": counts.to_numpy(),
        }
    )


def spending_mix(scored: pd.DataFrame) -> pd.DataFrame:
    """Average spend per product line for each segment (long format)."""
    frame = (
        scored.groupby("Cluster")[SPENDING_COLUMNS]
        .mean()
        .reset_index()
        .melt(id_vars="Cluster", var_name="Product", value_name="Spending")
    )
    frame["Product"] = (
        frame["Product"]
        .str.removeprefix("Mnt")
        .str.replace("Products", "", regex=False)
    )
    return frame


def pca_sample(scored: pd.DataFrame, max_points: int = 1200) -> pd.DataFrame:
    """Down-sample the PCA scatter so the chart stays responsive."""
    if len(scored) <= max_points:
        return scored[["PC 1", "PC 2", "Cluster"]].copy()
    sample = scored.sample(max_points, random_state=42)
    return sample[["PC 1", "PC 2", "Cluster"]].copy()


def compare_to_population(
    scored: pd.DataFrame, row: pd.Series, cluster: int
) -> pd.DataFrame:
    """Compare one customer with their segment and the whole base."""
    segment = scored.loc[scored["Cluster"] == cluster]
    rows = []
    for column in SUMMARY_NUMERIC_COLUMNS:
        rows.append(
            {
                "Metric": column.replace("_", " "),
                "Customer": float(row[column]),
                "Segment average": float(segment[column].mean()),
                "Population average": float(scored[column].mean()),
            }
        )
    return pd.DataFrame(rows)


def top_spending_products(row: pd.Series, top_n: int = 3) -> pd.DataFrame:
    values = {column: float(row[column]) for column in SPENDING_COLUMNS}
    table = pd.DataFrame(
        {"Product": list(values), "Spending": list(values.values())}
    )
    table["Product"] = (
        table["Product"]
        .str.removeprefix("Mnt")
        .str.replace("Products", "", regex=False)
    )
    return table.sort_values("Spending", ascending=False).head(top_n)
