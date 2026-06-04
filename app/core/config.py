from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    project_name: str = "IT Incident Prediction & SLA Risk Analyzer"
    project_root: Path = Path(__file__).resolve().parents[2]

    @property
    def model_path(self) -> Path:
        return self.project_root / "ml" / "artifacts" / "sla_model.joblib"

    @property
    def preprocessor_path(self) -> Path:
        return self.project_root / "ml" / "artifacts" / "preprocessor.joblib"

    @property
    def metrics_path(self) -> Path:
        return self.project_root / "ml" / "artifacts" / "metrics.json"

    @property
    def raw_data_path(self) -> Path:
        return self.project_root / "ml" / "data" / "raw" / "incidents.csv"


settings = Settings()
