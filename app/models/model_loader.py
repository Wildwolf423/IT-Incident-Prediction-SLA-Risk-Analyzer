import json
from functools import lru_cache
from typing import Any

import joblib

from app.core.config import settings


def are_artifacts_available() -> bool:
    return (
        settings.model_path.exists()
        and settings.preprocessor_path.exists()
        and settings.metrics_path.exists()
    )


def _missing_artifact_message() -> str:
    return (
        "Model artifacts are missing. Run `python ml/src/data_generation.py` "
        "and `python ml/src/train_model.py` before starting the API."
    )


@lru_cache(maxsize=1)
def load_model_bundle() -> tuple[Any, Any]:
    if not settings.model_path.exists() or not settings.preprocessor_path.exists():
        raise FileNotFoundError(_missing_artifact_message())
    model = joblib.load(settings.model_path)
    preprocessor = joblib.load(settings.preprocessor_path)
    return model, preprocessor


@lru_cache(maxsize=1)
def load_metrics() -> dict[str, Any]:
    if not settings.metrics_path.exists():
        raise FileNotFoundError(_missing_artifact_message())
    with settings.metrics_path.open("r", encoding="utf-8") as file:
        return json.load(file)
