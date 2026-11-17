"""Filesystem paths used by the segmentation app.

Keeping these in one module avoids path arithmetic in individual views and
keeps the app working regardless of the current working directory.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

TRAINING_DATA_PATH = DATA_DIR / "marketing_campaign_data.csv"
SEGMENTS_DATA_PATH = DATA_DIR / "customer_segments.csv"
BATCH_EXAMPLE_PATH = DATA_DIR / "batch_example.csv"
CLUSTER_PROFILE_PATH = DATA_DIR / "cluster_profile.csv"
CLUSTER_SELECTION_PATH = DATA_DIR / "cluster_selection_metrics.csv"
PCA_VARIANCE_PATH = DATA_DIR / "pca_variance.csv"

MODEL_BUNDLE_PATH = MODELS_DIR / "segmentation_pipeline.joblib"
LEGACY_MODEL_PATH = MODELS_DIR / "kmeans_model.joblib"
LEGACY_SCALERS_PATH = MODELS_DIR / "scalers.joblib"
