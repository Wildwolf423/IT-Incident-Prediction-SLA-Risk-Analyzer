from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from ml.src.data_generation import generate_incidents
from ml.src.evaluate_model import evaluate_binary_classifier
from ml.src.preprocessing import (
    CATEGORICAL_FEATURES,
    LEAKAGE_COLUMNS,
    NUMERIC_FEATURES,
    build_preprocessor,
    get_feature_names,
    split_features_target,
)
from shared.paths import ARTIFACT_DIR, METRICS_PATH, MODEL_PATH, PREPROCESSOR_PATH, RAW_DATA_PATH


def _load_or_create_dataset() -> pd.DataFrame:
    if not RAW_DATA_PATH.exists():
        RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate_incidents().to_csv(RAW_DATA_PATH, index=False)
    return pd.read_csv(RAW_DATA_PATH)


def train() -> dict:
    data = _load_or_create_dataset()
    features, target = split_features_target(data)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.20,
        random_state=42,
        stratify=target,
    )

    preprocessor = build_preprocessor()
    x_train_transformed = preprocessor.fit_transform(x_train)
    x_test_transformed = preprocessor.transform(x_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1_000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }

    trained_models: dict[str, Any] = {}
    model_metrics: dict[str, dict[str, Any]] = {}
    for model_name, model in models.items():
        model.fit(x_train_transformed, y_train)
        probabilities = model.predict_proba(x_test_transformed)[:, 1]
        model_metrics[model_name] = evaluate_binary_classifier(y_test.to_numpy(), probabilities)
        trained_models[model_name] = model

    selected_model_name = max(
        model_metrics,
        key=lambda name: (
            model_metrics[name]["recall"],
            model_metrics[name]["f1_score"],
            model_metrics[name]["roc_auc"],
        ),
    )
    selected_model = trained_models[selected_model_name]

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, MODEL_PATH)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    metrics = {
        "generated_at": datetime.now(UTC).isoformat(),
        "selected_model": selected_model_name,
        "selection_criteria": "Highest recall, then highest F1-score, then ROC-AUC.",
        "dataset": {
            "rows": int(len(data)),
            "breach_rate": round(float(target.mean()), 4),
            "test_size": 0.20,
        },
        "features": {
            "categorical": CATEGORICAL_FEATURES,
            "numeric": NUMERIC_FEATURES,
            "transformed_feature_count": len(get_feature_names(preprocessor)),
            "excluded_to_avoid_leakage": LEAKAGE_COLUMNS,
        },
        "models": model_metrics,
        "best_model_metrics": model_metrics[selected_model_name],
    }

    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    return metrics


def main() -> None:
    metrics = train()
    print(f"Selected model: {metrics['selected_model']}")
    print(json.dumps(metrics["best_model_metrics"], indent=2))
    print(f"Saved model artifacts to {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
