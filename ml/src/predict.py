from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from ml.src.preprocessing import REQUIRED_FEATURES, coerce_feature_types
from shared.domain import SAMPLE_INCIDENT
from shared.paths import MODEL_PATH, PREPROCESSOR_PATH


def predict_probability(incident: dict) -> float:
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    frame = coerce_feature_types(pd.DataFrame([incident], columns=REQUIRED_FEATURES))
    transformed = preprocessor.transform(frame)
    return float(model.predict_proba(transformed)[0][1])


def main() -> None:
    probability = predict_probability(SAMPLE_INCIDENT)
    print(json.dumps({"sla_breach_probability": round(probability, 4)}, indent=2))


if __name__ == "__main__":
    main()
