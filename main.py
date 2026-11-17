"""Customer Segmentation Studio - Streamlit entry point."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from segmentation.analytics import (
    segment_profile,
    segment_quality,
    segment_table,
)
from segmentation.config import (
    CLUSTER_SELECTION_PATH,
    MODEL_BUNDLE_PATH,
    PCA_VARIANCE_PATH,
    SEGMENTS_DATA_PATH,
    TRAINING_DATA_PATH,
)
from segmentation.pipeline import SegmentationPipeline
from segmentation.views import (
    render_about_tab,
    render_batch_tab,
    render_insights_tab,
    render_overview_tab,
    render_predict_tab,
)
from utils.cluster_interpretations import get_cluster_interpretations

st.set_page_config(
    page_title="Customer Segmentation Studio",
    page_icon=":material/groups:",
    layout="wide",
)


@st.cache_resource
def load_pipeline() -> SegmentationPipeline:
    return SegmentationPipeline.from_artifact(MODEL_BUNDLE_PATH)


@st.cache_data(show_spinner=False)
def load_csv(path: str, index_col: int | None = None) -> pd.DataFrame:
    return pd.read_csv(path, index_col=index_col)


def _fail(message: str) -> None:
    st.error(message)
    st.stop()


if not MODEL_BUNDLE_PATH.exists():
    _fail(
        f"Model artifact not found at {MODEL_BUNDLE_PATH}. "
        "Run `notebook.ipynb` to build it."
    )
if not SEGMENTS_DATA_PATH.exists():
    _fail(
        f"Scored reference data not found at {SEGMENTS_DATA_PATH}. "
        "Run `notebook.ipynb` to create it."
    )

pipeline = load_pipeline()
scored = load_csv(str(SEGMENTS_DATA_PATH))
training = load_csv(str(TRAINING_DATA_PATH), index_col=0)
interpretations = get_cluster_interpretations()

profile = segment_profile(scored)
quality = segment_quality(scored)

variance = (
    load_csv(str(PCA_VARIANCE_PATH))
    if PCA_VARIANCE_PATH.exists()
    else pd.DataFrame(columns=["component", "explained_variance_ratio", "cumulative_ratio"])
)
selection = (
    load_csv(str(CLUSTER_SELECTION_PATH), index_col=0)
    if CLUSTER_SELECTION_PATH.exists()
    else pd.DataFrame()
)

table = segment_table(scored, interpretations)
largest = table.loc[table["Customers"].idxmax()]

st.title("Customer Segmentation Studio")
st.caption(
    "Group customers by income, browsing, campaigns, spending, and conversion; "
    "score new customers into the same segments."
)

with st.container(horizontal=True):
    st.badge("K-means · 4 segments", icon=":material/hub:", color="blue")
    st.badge(
        f"{len(scored):,} customers",
        icon=":material/database:",
        color="gray",
    )
    st.badge(
        f"{len(variance)} PCA components",
        icon=":material/scatter_plot:",
        color="gray",
    )
    st.badge(
        f"Silhouette {quality['silhouette']:.3f}",
        icon=":material/rule:",
        color="gray",
    )
    st.badge(
        f"Largest: {largest['Segment']} ({largest['Share (%)']:.0f}%)",
        icon=":material/crowdsource:",
        color="gray",
    )

tab_overview, tab_predict, tab_batch, tab_insights, tab_about = st.tabs(
    ["Overview", "Predict", "Batch", "Insights", "About"]
)

with tab_overview:
    render_overview_tab(scored, profile, interpretations, quality)

with tab_predict:
    render_predict_tab(pipeline, scored, interpretations)

with tab_batch:
    render_batch_tab(pipeline, scored, interpretations)

with tab_insights:
    render_insights_tab(
        scored,
        pipeline.pca,
        interpretations,
        quality,
        variance,
        selection,
    )

with tab_about:
    render_about_tab(scored, training)
