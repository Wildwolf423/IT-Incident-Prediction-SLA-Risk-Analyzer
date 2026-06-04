from typing import Any

import pandas as pd

from app.api.schemas import IncidentRequest, PredictionResponse
from app.models.model_loader import load_model_bundle
from app.services.recommendation_service import (
    get_reason_codes,
    get_recommendation,
    get_risk_level,
)
from ml.src.preprocessing import REQUIRED_FEATURES, get_feature_names


def _incident_to_frame(incident: IncidentRequest) -> pd.DataFrame:
    row = incident.model_dump()
    return pd.DataFrame([row], columns=REQUIRED_FEATURES)


def predict_sla_risk(incident: IncidentRequest) -> PredictionResponse:
    model, preprocessor = load_model_bundle()
    row = _incident_to_frame(incident)
    transformed = preprocessor.transform(row)
    probability = float(model.predict_proba(transformed)[0][1])
    risk_level = get_risk_level(probability)
    return PredictionResponse(
        sla_breach_probability=round(probability, 4),
        risk_level=risk_level,
        recommended_action=get_recommendation(risk_level),
        reason_codes=get_reason_codes(incident.model_dump(), probability),
    )


def get_feature_importance(top_n: int = 10) -> dict[str, Any]:
    model, preprocessor = load_model_bundle()
    feature_names = get_feature_names(preprocessor)

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        importance_type = "feature_importances"
    elif hasattr(model, "coef_"):
        importances = abs(model.coef_[0])
        importance_type = "absolute_coefficients"
    else:
        return {
            "available": False,
            "message": "Feature importance is not available for the selected model.",
        }

    ranked = sorted(
        zip(feature_names, importances, strict=False),
        key=lambda item: item[1],
        reverse=True,
    )[:top_n]

    return {
        "available": True,
        "importance_type": importance_type,
        "top_features": [
            {"feature": feature, "importance": round(float(score), 6)} for feature, score in ranked
        ],
    }
