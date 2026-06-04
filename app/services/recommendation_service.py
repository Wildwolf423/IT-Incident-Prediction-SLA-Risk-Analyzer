from collections.abc import Mapping

LOW_RISK_THRESHOLD = 0.35
HIGH_RISK_THRESHOLD = 0.65

RECOMMENDATIONS = {
    "Low": "Handle through normal support process.",
    "Medium": "Prioritize ticket and review assignment group.",
    "High": "Escalate to second-level support and monitor closely.",
}

RISKY_CATEGORIES = {"Application", "Network", "Security"}


def get_risk_level(probability: float) -> str:
    if probability < LOW_RISK_THRESHOLD:
        return "Low"
    if probability < HIGH_RISK_THRESHOLD:
        return "Medium"
    return "High"


def get_recommendation(risk_level: str) -> str:
    return RECOMMENDATIONS[risk_level]


def get_reason_codes(incident: Mapping[str, object], probability: float) -> list[str]:
    reasons: list[str] = []

    if int(incident.get("number_of_reassignments", 0)) >= 3:
        reasons.append("High number of reassignments")
    if str(incident.get("category", "")) in RISKY_CATEGORIES:
        reasons.append(f"{incident['category']} category has elevated historical SLA risk")
    if int(incident.get("affected_users", 0)) >= 20:
        reasons.append("High number of affected users")
    if bool(incident.get("is_weekend", False)):
        reasons.append("Weekend incidents have higher support coverage risk")
    if str(incident.get("priority", "")) in {"High", "Critical"}:
        reasons.append("High-priority incident has a stricter SLA window")
    if float(incident.get("sla_target_hours", 999)) <= 8:
        reasons.append("Short SLA target leaves limited recovery time")

    if not reasons:
        risk_level = get_risk_level(probability)
        if risk_level == "Low":
            reasons.append("Incident profile is similar to historically low-risk tickets")
        else:
            reasons.append("Combined incident attributes indicate elevated SLA risk")

    return reasons[:5]
