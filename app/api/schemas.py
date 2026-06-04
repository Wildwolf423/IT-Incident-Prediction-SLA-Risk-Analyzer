from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class IncidentRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
        }
    )

    category: str
    subcategory: str
    priority: str
    impact: str
    urgency: str
    assignment_group: str
    channel: str
    created_hour: int = Field(ge=0, le=23)
    created_day_of_week: str
    is_weekend: bool
    number_of_reassignments: int = Field(ge=0)
    number_of_updates: int = Field(ge=0)
    customer_type: str
    affected_users: int = Field(ge=1)
    previous_incidents_for_service: int = Field(ge=0)
    sla_target_hours: float = Field(gt=0)


class PredictionResponse(BaseModel):
    sla_breach_probability: float = Field(ge=0, le=1)
    risk_level: Literal["Low", "Medium", "High"]
    recommended_action: str
    reason_codes: list[str]


class RootResponse(BaseModel):
    project: str
    status: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
