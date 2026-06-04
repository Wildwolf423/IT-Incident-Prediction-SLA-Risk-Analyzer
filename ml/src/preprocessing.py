from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET_COLUMN = "sla_breached"

CATEGORICAL_FEATURES = [
    "category",
    "subcategory",
    "priority",
    "impact",
    "urgency",
    "assignment_group",
    "channel",
    "created_day_of_week",
    "customer_type",
]

NUMERIC_FEATURES = [
    "created_hour",
    "is_weekend",
    "number_of_reassignments",
    "number_of_updates",
    "affected_users",
    "previous_incidents_for_service",
    "sla_target_hours",
]

REQUIRED_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
LEAKAGE_COLUMNS = ["incident_id", "resolution_time_hours", TARGET_COLUMN]


def build_preprocessor() -> ColumnTransformer:
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def coerce_feature_types(features: pd.DataFrame) -> pd.DataFrame:
    clean = features.copy()
    clean["is_weekend"] = clean["is_weekend"].astype(int)
    for column in NUMERIC_FEATURES:
        clean[column] = pd.to_numeric(clean[column])
    for column in CATEGORICAL_FEATURES:
        clean[column] = clean[column].astype(str)
    return clean[REQUIRED_FEATURES]


def split_features_target(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    missing = [
        column for column in REQUIRED_FEATURES + [TARGET_COLUMN] if column not in data.columns
    ]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    features = coerce_feature_types(data[REQUIRED_FEATURES])
    target = data[TARGET_COLUMN].astype(int)
    return features, target


def get_feature_names(preprocessor: Any) -> list[str]:
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        return REQUIRED_FEATURES
