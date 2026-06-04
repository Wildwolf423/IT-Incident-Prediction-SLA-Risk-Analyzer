from app.api.schemas import IncidentRequest
from app.services.prediction_service import predict_sla_risk


def test_prediction_service_returns_probability_and_risk() -> None:
    incident = IncidentRequest(
        category="Application",
        subcategory="Login issue",
        priority="High",
        impact="Medium",
        urgency="High",
        assignment_group="Application Support",
        channel="Portal",
        created_hour=9,
        created_day_of_week="Monday",
        is_weekend=False,
        number_of_reassignments=3,
        number_of_updates=5,
        customer_type="Internal",
        affected_users=25,
        previous_incidents_for_service=12,
        sla_target_hours=8,
    )

    response = predict_sla_risk(incident)

    assert 0 <= response.sla_breach_probability <= 1
    assert response.risk_level in {"Low", "Medium", "High"}
    assert response.recommended_action
    assert response.reason_codes
