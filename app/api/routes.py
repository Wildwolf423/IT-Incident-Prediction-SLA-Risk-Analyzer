from fastapi import APIRouter, HTTPException

from app.api.schemas import HealthResponse, IncidentRequest, PredictionResponse, RootResponse
from app.models.model_loader import are_artifacts_available, load_metrics
from app.services.prediction_service import get_feature_importance, predict_sla_risk

router = APIRouter()


@router.get("/", response_model=RootResponse)
def root() -> RootResponse:
    return RootResponse(project="IT Incident Prediction & SLA Risk Analyzer", status="running")


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="healthy", model_loaded=are_artifacts_available())


@router.post("/predict-sla-risk", response_model=PredictionResponse)
def predict_endpoint(incident: IncidentRequest) -> PredictionResponse:
    try:
        return predict_sla_risk(incident)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/model-metrics")
def model_metrics() -> dict:
    try:
        return load_metrics()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/feature-importance")
def feature_importance() -> dict:
    try:
        return get_feature_importance(top_n=10)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
