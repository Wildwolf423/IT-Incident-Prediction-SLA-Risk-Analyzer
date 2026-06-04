from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

SAMPLE_INCIDENT = {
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
