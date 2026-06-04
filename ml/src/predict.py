from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from preprocessing import REQUIRED_FEATURES, coerce_feature_types

ML_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ML_ROOT / "artifacts" / "sla_model.joblib"
PREPROCESSOR_PATH = ML_ROOT / "artifacts" / "preprocessor.joblib"

EXAMPLE_INCIDENT = {
    "category": "Application",
    "subcategory": "Login issue",
    "priority": "High",
    "impact": "Medium",
    "urgency": "High",
    "assignment_group": "Application Support",
    "channel": "Portal",
    "created_hour": 9,
    "created_day_of_week": "Monday",
    "is_weekend": False,
    "number_of_reassignments": 3,
    "number_of_updates": 5,
    "customer_type": "Internal",
    "affected_users": 25,
    "previous_incidents_for_service": 12,
    "sla_target_hours": 8,
}


def predict_probability(incident: dict) -> float:
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    frame = coerce_feature_types(pd.DataFrame([incident], columns=REQUIRED_FEATURES))
    transformed = preprocessor.transform(frame)
    return float(model.predict_proba(transformed)[0][1])


def main() -> None:
    probability = predict_probability(EXAMPLE_INCIDENT)
    print(json.dumps({"sla_breach_probability": round(probability, 4)}, indent=2))


if __name__ == "__main__":
    main()
