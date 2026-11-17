"""Scoring pipeline for the customer segmentation model.

The notebook fits the encoders, scalers, PCA, and KMeans and stores them in one
joblib bundle. This module rebuilds the exact same transformations for new
customer rows so the app never has to guess the training order.

``utils/`` is treated as a vendored package and is kept untouched; everything
specific to this dataset lives here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd

from utils import feature_encoding, feature_scaling

from .features import engineer_features
from .schema import (
    CAMPAIGN_COLUMNS,
    DATETIME_COLUMN,
    DROP_COLUMNS,
    IGNORED_INPUT_COLUMNS,
    LOG_SCALE_COLUMNS,
    MIDDLE_AGE_THRESHOLD,
    NOMINAL_COLUMNS,
    ORDINAL_CATEGORIES,
    ORDINAL_COLUMNS,
    PURCHASE_COLUMNS,
    REFERENCE_YEAR,
    REQUIRED_INPUT_COLUMNS,
    SCALING_CONFIG,
    SENIOR_AGE_THRESHOLD,
    SPENDING_COLUMNS,
)

ARTIFACT_SCHEMA_VERSION = 1

ARTIFACT_KEYS = {
    "kmeans",
    "pca",
    "encoders",
    "scalers",
    "feature_columns",
    "income_median",
}


@dataclass
class SegmentationPipeline:
    """Turns raw customer rows into the exact matrix the model expects."""

    kmeans: Any
    pca: Any
    encoders: Dict[str, Any]
    scalers: Dict[str, Any]
    feature_columns: List[str]
    income_median: float
    numeric_fill_values: Dict[str, float]
    categorical_fill_values: Dict[str, str]
    middle_age_threshold: int = MIDDLE_AGE_THRESHOLD
    senior_age_threshold: int = SENIOR_AGE_THRESHOLD
    reference_year: int = REFERENCE_YEAR
    scaling_config: Optional[Dict[str, Any]] = None
    log_scale_columns: Optional[List[str]] = None

    def __post_init__(self) -> None:
        self.scaling_config = self.scaling_config or SCALING_CONFIG
        self.log_scale_columns = self.log_scale_columns or LOG_SCALE_COLUMNS

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def from_artifact(
        cls, artifact: Union[str, Path, Mapping[str, Any]]
    ) -> "SegmentationPipeline":
        """Load a bundle from disk or wrap an in-memory artifact dict."""
        if isinstance(artifact, Mapping):
            payload = dict(artifact)
        else:
            payload = joblib.load(Path(artifact))

        missing = sorted(ARTIFACT_KEYS - set(payload))
        if missing:
            raise ValueError(
                "Artifact is missing required keys: " + ", ".join(missing)
            )

        return cls(
            kmeans=payload["kmeans"],
            pca=payload["pca"],
            encoders=payload["encoders"],
            scalers=payload["scalers"],
            feature_columns=list(payload["feature_columns"]),
            income_median=float(payload["income_median"]),
            numeric_fill_values=dict(payload.get("numeric_fill_values", {})),
            categorical_fill_values=dict(
                payload.get("categorical_fill_values", {})
            ),
            middle_age_threshold=int(
                payload.get("middle_age_threshold", MIDDLE_AGE_THRESHOLD)
            ),
            senior_age_threshold=int(
                payload.get("senior_age_threshold", SENIOR_AGE_THRESHOLD)
            ),
            reference_year=int(payload.get("reference_year", REFERENCE_YEAR)),
            scaling_config=payload.get("scaling_config") or SCALING_CONFIG,
            log_scale_columns=payload.get("log_scale_columns")
            or LOG_SCALE_COLUMNS,
        )

    # ------------------------------------------------------------------
    # Steps
    # ------------------------------------------------------------------
    def validate(self, data: pd.DataFrame) -> None:
        """Raise a readable error when required raw fields are absent."""
        missing = [
            column
            for column in REQUIRED_INPUT_COLUMNS
            if column not in data.columns
        ]
        if missing:
            raise ValueError(
                "Missing required columns: " + ", ".join(missing)
            )

    def clean(self, data: pd.DataFrame) -> pd.DataFrame:
        """Parse dates, coerce numerics, impute, and drop unused columns."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame.")
        self.validate(data)

        frame = data.copy()
        frame = frame.drop(
            columns=[c for c in IGNORED_INPUT_COLUMNS if c in frame.columns]
        )

        timestamps = pd.to_datetime(
            frame[DATETIME_COLUMN], errors="coerce", dayfirst=True
        )
        if timestamps.isna().any():
            bad = int(timestamps.isna().sum())
            raise ValueError(
                f"{bad} row(s) have an unparseable {DATETIME_COLUMN}. "
                "Use a day-first date such as 04-09-2012."
            )
        frame[DATETIME_COLUMN] = timestamps

        for column, value in self.numeric_fill_values.items():
            if column not in frame.columns:
                continue
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
            frame[column] = frame[column].fillna(value)

        for column, value in self.categorical_fill_values.items():
            if column in frame.columns:
                frame[column] = frame[column].fillna(value)

        # Any remaining numeric gaps (unseen columns or partial rows) become 0
        # so the encoder and scaler always receive finite values.
        numeric = frame.select_dtypes(include=[np.number]).columns
        frame[numeric] = frame[numeric].fillna(0.0)

        frame["Income"] = frame["Income"].fillna(self.income_median)
        return frame

    def engineer(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create the behavioural features used by the clustering model."""
        frame = data.copy()
        if "Age" not in frame.columns and "Year_Birth" in frame.columns:
            frame["Age"] = self.reference_year - frame["Year_Birth"]

        engineered = engineer_features(
            frame,
            reference_year=self.reference_year,
            middle_age_threshold=self.middle_age_threshold,
            senior_age_threshold=self.senior_age_threshold,
        )
        engineered["Age"] = engineered["Age"].fillna(
            self.numeric_fill_values.get("Age", 0)
        )
        return engineered

    def encode(self, data: pd.DataFrame) -> pd.DataFrame:
        """Encode categoricals and align to the training feature order."""
        frame = data.drop(
            columns=[c for c in DROP_COLUMNS if c in data.columns]
        )

        encoded, _ = feature_encoding(
            frame,
            ordinal_columns=ORDINAL_COLUMNS,
            ordinal_categories=ORDINAL_CATEGORIES,
            nominal_columns=NOMINAL_COLUMNS,
            drop_first=True,
            handle_unknown="ignore",
            encoders=self.encoders,
        )

        encoded = encoded.reindex(columns=self.feature_columns, fill_value=0)
        return encoded.astype(float)

    def scale(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted min-max, standard, and log-standard scalers."""
        scaled, _ = feature_scaling(
            data,
            scaling_config=self.scaling_config,
            scaler=self.scalers,
        )
        scaled, _ = feature_scaling(
            scaled,
            columns=self.log_scale_columns,
            method="standard",
            scaler=self.scalers["log_standard"],
            apply_log=True,
        )
        return scaled

    def reduce(self, data: pd.DataFrame) -> pd.DataFrame:
        """Project the scaled features onto the fitted principal components."""
        values = self.pca.transform(data[self.feature_columns])
        columns = [f"PC {i}" for i in range(1, values.shape[1] + 1)]
        return pd.DataFrame(values, index=data.index, columns=columns)

    def predict_from_pca(self, pca_frame: pd.DataFrame) -> pd.Series:
        labels = self.kmeans.predict(pca_frame.to_numpy(dtype=float))
        return pd.Series(labels, index=pca_frame.index, name="Cluster")

    # ------------------------------------------------------------------
    # Composite helpers
    # ------------------------------------------------------------------
    def transform(
        self, data: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
        """Return scaled features, PCA components, and cluster labels."""
        cleaned = self.clean(data)
        engineered = self.engineer(cleaned)
        encoded = self.encode(engineered)
        scaled = self.scale(encoded)
        pca_frame = self.reduce(scaled)
        labels = self.predict_from_pca(pca_frame)
        return scaled, pca_frame, labels

    def predict(self, data: pd.DataFrame) -> pd.Series:
        """Assign a segment to every row of raw customer data."""
        return self.transform(data)[2]

    def score_frame(self, data: pd.DataFrame) -> pd.DataFrame:
        """Return engineered raw rows with cluster and PCA coordinates.

        Keeping the engineered columns makes it possible to profile segments
        and render the app charts without re-running the notebook.
        """
        cleaned = self.clean(data)
        engineered = self.engineer(cleaned)
        encoded = self.encode(engineered)
        scaled = self.scale(encoded)
        pca_frame = self.reduce(scaled)
        labels = self.predict_from_pca(pca_frame)

        scored = engineered.copy()
        scored["Cluster"] = labels.to_numpy()
        scored["PC 1"] = pca_frame["PC 1"].to_numpy()
        scored["PC 2"] = pca_frame["PC 2"].to_numpy()
        return scored


def build_artifact(
    kmeans: Any,
    pca: Any,
    encoders: Dict[str, Any],
    scalers: Dict[str, Any],
    feature_columns: Iterable[str],
    income_median: float,
    numeric_fill_values: Optional[Dict[str, float]] = None,
    categorical_fill_values: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Assemble the dict saved by the notebook as the deployable artifact."""
    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "kmeans": kmeans,
        "pca": pca,
        "encoders": encoders,
        "scalers": scalers,
        "feature_columns": list(feature_columns),
        "income_median": float(income_median),
        "numeric_fill_values": numeric_fill_values or {},
        "categorical_fill_values": categorical_fill_values or {},
        "middle_age_threshold": MIDDLE_AGE_THRESHOLD,
        "senior_age_threshold": SENIOR_AGE_THRESHOLD,
        "reference_year": REFERENCE_YEAR,
        "scaling_config": SCALING_CONFIG,
        "log_scale_columns": list(LOG_SCALE_COLUMNS),
    }
