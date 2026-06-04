from app.services.recommendation_service import get_recommendation, get_risk_level


def test_risk_thresholds() -> None:
    assert get_risk_level(0.20) == "Low"
    assert get_risk_level(0.35) == "Medium"
    assert get_risk_level(0.65) == "High"


def test_recommendations_for_all_risk_levels() -> None:
    assert get_recommendation("Low") == "Handle through normal support process."
    assert get_recommendation("Medium") == "Prioritize ticket and review assignment group."
    assert get_recommendation("High") == "Escalate to second-level support and monitor closely."
