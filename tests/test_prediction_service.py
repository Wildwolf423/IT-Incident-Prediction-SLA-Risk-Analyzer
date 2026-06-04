from app.api.schemas import IncidentRequest
from app.services.prediction_service import predict_sla_risk
from shared.domain import SAMPLE_INCIDENT


def test_prediction_service_returns_probability_and_risk() -> None:
    incident = IncidentRequest(**SAMPLE_INCIDENT)

    response = predict_sla_risk(incident)

    assert 0 <= response.sla_breach_probability <= 1
    assert response.risk_level in {"Low", "Medium", "High"}
    assert response.recommended_action
    assert response.reason_codes
