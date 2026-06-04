from pathlib import Path
from typing import Final

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
ML_ROOT: Final[Path] = PROJECT_ROOT / "ml"

RAW_DATA_PATH: Final[Path] = ML_ROOT / "data" / "raw" / "incidents.csv"
PROCESSED_DATA_DIR: Final[Path] = ML_ROOT / "data" / "processed"
ARTIFACT_DIR: Final[Path] = ML_ROOT / "artifacts"
MODEL_PATH: Final[Path] = ARTIFACT_DIR / "sla_model.joblib"
PREPROCESSOR_PATH: Final[Path] = ARTIFACT_DIR / "preprocessor.joblib"
METRICS_PATH: Final[Path] = ARTIFACT_DIR / "metrics.json"
