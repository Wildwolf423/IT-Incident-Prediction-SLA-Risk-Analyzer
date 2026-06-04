from fastapi.testclient import TestClient

from app.main import app
from shared.domain import SAMPLE_INCIDENT

client = TestClient(app)


def test_root_endpoint() -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["project"] == "IT Incident Prediction & SLA Risk Analyzer"
    assert response.json()["status"] == "running"


def test_health_endpoint() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_prediction_endpoint() -> None:
    response = client.post("/predict-sla-risk", json=SAMPLE_INCIDENT)

    assert response.status_code == 200
    payload = response.json()
    assert 0 <= payload["sla_breach_probability"] <= 1
    assert payload["risk_level"] in {"Low", "Medium", "High"}
    assert payload["recommended_action"]
    assert isinstance(payload["reason_codes"], list)


def test_model_metrics_endpoint() -> None:
    response = client.get("/model-metrics")

    assert response.status_code == 200
    payload = response.json()
    assert "selected_model" in payload
    assert "models" in payload
    assert "best_model_metrics" in payload
    assert "recall" in payload["best_model_metrics"]


def test_feature_importance_endpoint() -> None:
    response = client.get("/feature-importance")

    assert response.status_code == 200
    payload = response.json()
    assert payload["available"] is True
    assert payload["importance_type"]
    assert len(payload["top_features"]) <= 10
    assert {"feature", "importance"} <= set(payload["top_features"][0])


def test_prediction_endpoint_rejects_invalid_category() -> None:
    invalid_incident = {**SAMPLE_INCIDENT, "category": "Facilities"}

    response = client.post("/predict-sla-risk", json=invalid_incident)

    assert response.status_code == 422


def test_prediction_endpoint_rejects_invalid_hour() -> None:
    invalid_incident = {**SAMPLE_INCIDENT, "created_hour": 24}

    response = client.post("/predict-sla-risk", json=invalid_incident)

    assert response.status_code == 422
