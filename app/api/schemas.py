from pydantic import BaseModel, ConfigDict, Field

from shared.domain import (
    SAMPLE_INCIDENT,
    AssignmentGroup,
    Category,
    Channel,
    CustomerType,
    DayOfWeek,
    Impact,
    Priority,
    RiskLevel,
    Urgency,
)


class IncidentRequest(BaseModel):
    model_config = ConfigDict(
        use_enum_values=True,
        json_schema_extra={"example": SAMPLE_INCIDENT},
    )

    category: Category
    subcategory: str
    priority: Priority
    impact: Impact
    urgency: Urgency
    assignment_group: AssignmentGroup
    channel: Channel
    created_hour: int = Field(ge=0, le=23)
    created_day_of_week: DayOfWeek
    is_weekend: bool
    number_of_reassignments: int = Field(ge=0)
    number_of_updates: int = Field(ge=0)
    customer_type: CustomerType
    affected_users: int = Field(ge=1)
    previous_incidents_for_service: int = Field(ge=0)
    sla_target_hours: float = Field(gt=0)


class PredictionResponse(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    sla_breach_probability: float = Field(ge=0, le=1)
    risk_level: RiskLevel
    recommended_action: str
    reason_codes: list[str]


class RootResponse(BaseModel):
    project: str
    status: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ClassifierMetrics(BaseModel):
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    confusion_matrix: list[list[int]]


class DatasetMetrics(BaseModel):
    rows: int
    breach_rate: float
    test_size: float


class FeatureMetadata(BaseModel):
    categorical: list[str]
    numeric: list[str]
    transformed_feature_count: int
    excluded_to_avoid_leakage: list[str]


class ModelMetricsResponse(BaseModel):
    generated_at: str
    selected_model: str
    selection_criteria: str
    dataset: DatasetMetrics
    features: FeatureMetadata
    models: dict[str, ClassifierMetrics]
    best_model_metrics: ClassifierMetrics


class FeatureImportanceItem(BaseModel):
    feature: str
    importance: float


class FeatureImportanceResponse(BaseModel):
    available: bool
    importance_type: str | None = None
    top_features: list[FeatureImportanceItem] = Field(default_factory=list)
    message: str | None = None
