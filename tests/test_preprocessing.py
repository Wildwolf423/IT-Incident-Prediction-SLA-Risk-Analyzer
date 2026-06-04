import pandas as pd
import pytest

from ml.src.preprocessing import REQUIRED_FEATURES, split_features_target


def test_split_features_target_rejects_missing_required_columns() -> None:
    incomplete_data = pd.DataFrame({"sla_breached": [0]})

    with pytest.raises(ValueError, match="Dataset is missing required columns"):
        split_features_target(incomplete_data)


def test_split_features_target_returns_required_feature_order() -> None:
    data = pd.DataFrame(
        [
            {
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
                "sla_breached": 1,
            }
        ]
    )

    features, target = split_features_target(data)

    assert list(features.columns) == REQUIRED_FEATURES
    assert target.tolist() == [1]
