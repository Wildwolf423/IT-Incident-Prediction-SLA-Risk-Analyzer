from dataclasses import dataclass
from pathlib import Path

from shared.paths import METRICS_PATH, MODEL_PATH, PREPROCESSOR_PATH, PROJECT_ROOT, RAW_DATA_PATH


@dataclass(frozen=True)
class Settings:
    project_name: str = "IT Incident Prediction & SLA Risk Analyzer"
    project_root: Path = PROJECT_ROOT

    @property
    def model_path(self) -> Path:
        return MODEL_PATH

    @property
    def preprocessor_path(self) -> Path:
        return PREPROCESSOR_PATH

    @property
    def metrics_path(self) -> Path:
        return METRICS_PATH

    @property
    def raw_data_path(self) -> Path:
        return RAW_DATA_PATH


settings = Settings()
