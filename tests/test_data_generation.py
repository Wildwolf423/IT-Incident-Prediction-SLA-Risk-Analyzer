from ml.src.data_generation import generate_incidents
from ml.src.preprocessing import LEAKAGE_COLUMNS, REQUIRED_FEATURES, TARGET_COLUMN


def test_generate_incidents_returns_expected_columns_and_row_count() -> None:
    data = generate_incidents(n_rows=100, seed=123)
    expected_columns = set(REQUIRED_FEATURES + LEAKAGE_COLUMNS)

    assert len(data) == 100
    assert set(data.columns) == expected_columns
    assert set(data[TARGET_COLUMN].unique()) <= {0, 1}
    assert data["incident_id"].is_unique
