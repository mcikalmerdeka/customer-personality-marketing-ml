"""Behavioural feature engineering shared by the notebook and the app.

Keeping the formulas in one place prevents the training notebook and the
scoring pipeline from drifting apart.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import (
    CAMPAIGN_COLUMNS,
    DATETIME_COLUMN,
    MIDDLE_AGE_THRESHOLD,
    PURCHASE_COLUMNS,
    REFERENCE_YEAR,
    SENIOR_AGE_THRESHOLD,
    SPENDING_COLUMNS,
)

ENGINEERED_COLUMNS = [
    "Age",
    "Age_Group",
    "Num_Child",
    "Membership_Duration",
    "Total_Acc_Camp",
    "Total_Spending",
    "Total_Purchases",
    "CVR",
]


def engineer_features(
    frame: pd.DataFrame,
    *,
    reference_year: int = REFERENCE_YEAR,
    middle_age_threshold: int = MIDDLE_AGE_THRESHOLD,
    senior_age_threshold: int = SENIOR_AGE_THRESHOLD,
) -> pd.DataFrame:
    """Add the segmentation features to a cleaned raw customer frame.

    Expects ``Year_Birth``, ``Dt_Customer`` (datetime), ``Kidhome``,
    ``Teenhome``, the five campaign flags, six spending columns, four purchase
    channels, and ``NumWebVisitsMonth``.
    """
    missing = [
        column
        for column in (
            "Year_Birth",
            DATETIME_COLUMN,
            "Kidhome",
            "Teenhome",
            "NumWebVisitsMonth",
            *CAMPAIGN_COLUMNS,
            *SPENDING_COLUMNS,
            *PURCHASE_COLUMNS,
        )
        if column not in frame.columns
    ]
    if missing:
        raise ValueError(
            "Cannot engineer features; missing columns: " + ", ".join(missing)
        )
    if not pd.api.types.is_datetime64_any_dtype(frame[DATETIME_COLUMN]):
        raise ValueError(
            f"{DATETIME_COLUMN} must be parsed to datetime before feature "
            "engineering; call pd.to_datetime(..., dayfirst=True) first."
        )

    engineered = frame.copy()
    engineered["Age"] = reference_year - engineered["Year_Birth"]
    engineered["Age_Group"] = np.select(
        [
            engineered["Age"] >= senior_age_threshold,
            engineered["Age"] >= middle_age_threshold,
        ],
        ["Senior Adult", "Middle Adult"],
        default="Young Adult",
    )
    engineered["Num_Child"] = engineered["Kidhome"] + engineered["Teenhome"]
    engineered["Membership_Duration"] = (
        reference_year - engineered[DATETIME_COLUMN].dt.year
    )
    engineered["Total_Acc_Camp"] = (
        engineered[CAMPAIGN_COLUMNS].sum(axis=1).astype("int64")
    )
    engineered["Total_Spending"] = (
        engineered[SPENDING_COLUMNS].sum(axis=1).astype("int64")
    )
    engineered["Total_Purchases"] = (
        engineered[PURCHASE_COLUMNS].sum(axis=1).astype("int64")
    )

    visits = engineered["NumWebVisitsMonth"].replace(0, np.nan)
    engineered["CVR"] = (engineered["Total_Purchases"] / visits).round(2)
    engineered["CVR"] = (
        engineered["CVR"].replace([np.inf, -np.inf], 0).fillna(0.0)
    )

    engineered["Membership_Duration"] = engineered[
        "Membership_Duration"
    ].fillna(0)
    return engineered
