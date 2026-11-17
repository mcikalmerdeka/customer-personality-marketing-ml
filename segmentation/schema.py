"""Dataset schema and feature metadata for the customer segmentation app.

This module is the single source of truth for column names, model inputs, and
preprocessing settings. It has no Streamlit, pandas, or modelling imports, so
the notebook, pipeline, and views can all import it without creating a cycle.
"""

from __future__ import annotations

from typing import Dict, List

TARGET_EDA_COLUMN = "Response"
DATETIME_COLUMN = "Dt_Customer"

SPENDING_COLUMNS: List[str] = [
    "MntCoke",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds",
]

PURCHASE_COLUMNS: List[str] = [
    "NumDealsPurchases",
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",
]

CAMPAIGN_COLUMNS: List[str] = [
    "AcceptedCmp1",
    "AcceptedCmp2",
    "AcceptedCmp3",
    "AcceptedCmp4",
    "AcceptedCmp5",
]

# Columns used for clustering after feature engineering and encoding.
ENGINEERED_NUMERIC_COLUMNS: List[str] = [
    "Age",
    "Num_Child",
    "Membership_Duration",
    "Total_Acc_Camp",
    "Total_Spending",
    "Total_Purchases",
    "CVR",
]

# Raw columns the scoring pipeline needs. ID, Z_* constants, and Response are
# accepted but ignored so a source CSV can be uploaded unchanged.
REQUIRED_INPUT_COLUMNS: List[str] = [
    "Year_Birth",
    "Education",
    "Marital_Status",
    "Income",
    "Kidhome",
    "Teenhome",
    DATETIME_COLUMN,
    "Recency",
    *SPENDING_COLUMNS,
    *PURCHASE_COLUMNS,
    "NumWebVisitsMonth",
    *CAMPAIGN_COLUMNS,
    "Complain",
]

# Columns ignored during scoring. Z_CostContact/Z_Revenue are constants and
# Response is only used for EDA, never for unsupervised learning.
IGNORED_INPUT_COLUMNS: List[str] = [
    "ID",
    "Z_CostContact",
    "Z_Revenue",
    "Response",
]

# Columns removed before encoding. Year_Birth and Dt_Customer are replaced by
# the engineered Age, Membership_Duration, and Age_Group features.
DROP_COLUMNS: List[str] = [
    "ID",
    "Year_Birth",
    DATETIME_COLUMN,
    "Z_CostContact",
    "Z_Revenue",
    "Response",
]

# Outlier bounds from the original analysis: only the most extreme tails.
OUTLIER_COLUMNS: List[str] = [
    "Year_Birth",
    "Income",
    "MntMeatProducts",
    "MntSweetProducts",
    "NumWebPurchases",
    "NumCatalogPurchases",
]

ORDINAL_COLUMNS: List[str] = ["Education", "Age_Group"]
ORDINAL_CATEGORIES: Dict[str, List[str]] = {
    "Education": ["SMA", "D3", "S1", "S2", "S3"],
    "Age_Group": ["Young Adult", "Middle Adult", "Senior Adult"],
}
NOMINAL_COLUMNS: List[str] = ["Marital_Status"]

# Feature scaling groups. Spending is heavily skewed, so it gets log1p before
# standardization; counts are bounded and mapped to [0, 1].
LOG_SCALE_COLUMNS: List[str] = [
    *SPENDING_COLUMNS,
    "Total_Spending",
    "CVR",
]
COUNT_SCALE_COLUMNS: List[str] = [
    "NumWebVisitsMonth",
    *PURCHASE_COLUMNS,
    "Total_Purchases",
]
STANDARD_SCALE_COLUMNS: List[str] = [
    "Income",
    "Age",
    "Recency",
    "Membership_Duration",
]

SCALING_CONFIG: Dict[str, Dict[str, List[str]]] = {
    "minmax": {"columns": COUNT_SCALE_COLUMNS},
    "standard": {"columns": STANDARD_SCALE_COLUMNS},
}

MIDDLE_AGE_THRESHOLD = 40
SENIOR_AGE_THRESHOLD = 60
REFERENCE_YEAR = 2026

N_CLUSTERS = 4
PCA_VARIANCE = 0.85
RANDOM_STATE = 42
K_RANGE = range(2, 11)

# Features compared across segments in the app and notebook.
SUMMARY_NUMERIC_COLUMNS: List[str] = [
    "Income",
    "NumWebVisitsMonth",
    "Total_Acc_Camp",
    "Total_Spending",
    "Total_Purchases",
    "CVR",
]

SEGMENT_COLORS: Dict[int, str] = {
    0: "#0D9488",
    1: "#D97706",
    2: "#2563EB",
    3: "#BE123C",
}

# Short list shown in the app's single-customer form.
AGE_HELP = "Age in years; converted back to a birth year internally."
