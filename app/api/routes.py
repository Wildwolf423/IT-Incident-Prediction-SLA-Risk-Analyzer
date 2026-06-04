from collections.abc import Callable

from fastapi import APIRouter, HTTPException

from app.api.schemas import (
    FeatureImportanceResponse,
    HealthResponse,
    IncidentRequest,
    ModelMetricsResponse,
    PredictionResponse,
    RootResponse,
)
from app.models.model_loader import are_artifacts_available, load_metrics
from app.services.prediction_service import get_feature_importance, predict_sla_risk

router = APIRouter()


def _with_artifact_error[T](handler: Callable[[], T]) -> T:
    try:
        return handler()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/", response_model=RootResponse)
def root() -> RootResponse:
    return RootResponse(project="IT Incident Prediction & SLA Risk Analyzer", status="running")


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="healthy", model_loaded=are_artifacts_available())


@router.post("/predict-sla-risk", response_model=PredictionResponse)
def predict_endpoint(incident: IncidentRequest) -> PredictionResponse:
    return _with_artifact_error(lambda: predict_sla_risk(incident))


@router.get("/model-metrics", response_model=ModelMetricsResponse)
def model_metrics() -> ModelMetricsResponse:
    return _with_artifact_error(lambda: ModelMetricsResponse.model_validate(load_metrics()))


@router.get("/feature-importance", response_model=FeatureImportanceResponse)
def feature_importance() -> FeatureImportanceResponse:
    return _with_artifact_error(
        lambda: FeatureImportanceResponse.model_validate(get_feature_importance(top_n=10))
    )
