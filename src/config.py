"""Reproducible configuration for the SDSS17 project."""
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ID = "fedesoriano/stellar-classification-dataset-sdss17"
CSV_NAME = "star_classification.csv"
RANDOM_STATE = 42
VALIDATION_SAMPLE_SIZE = 5_000
TEST_SIZE = 0.20

BANDS = ["u", "g", "r", "i", "z"]
RAW_FEATURES = [*BANDS, "redshift"]
COLOR_PAIRS = [("u", "g"), ("g", "r"), ("r", "i"), ("i", "z")]
COLOR_FEATURES = [f"{a}_{b}" for a, b in COLOR_PAIRS]
FEATURES = [*BANDS, *COLOR_FEATURES, "signed_log_redshift"]
# Same LabelEncoder alphabetical mapping as the original notebook.
CLASS_MAPPING = {"GALAXY": 0, "QSO": 1, "STAR": 2}

MODEL_HYPERPARAMETERS: dict[str, Any] = {
    "n_estimators": 587,
    "learning_rate": 0.0167,
    "max_depth": 9,
    "min_child_weight": 2,
    "subsample": 0.8253,
    "colsample_bytree": 0.8430,
    "reg_lambda": 5.8723,
    "tree_method": "hist",
    "eval_metric": "mlogloss",
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
}

# Configuraciones pareadas para la comparación académica. Ambos modelos usan
# los mismos parámetros de evaluación y semilla; n_jobs=1 limita el uso de CPU.
COMPARISON_SAMPLE_SIZE = 1_000
BASELINE_HYPERPARAMETERS: dict[str, Any] = {
    "n_estimators": 100,
    "learning_rate": 0.1,
    "max_depth": 3,
    "min_child_weight": 1,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "eval_metric": "mlogloss",
    "n_jobs": 1,
    "random_state": RANDOM_STATE,
}
CHALLENGER_HYPERPARAMETERS: dict[str, Any] = {
    **MODEL_HYPERPARAMETERS,
    "n_jobs": 1,
}

# MLflow: por defecto usa el servidor que define la variable de entorno
# MLFLOW_TRACKING_URI (en Docker: http://mlflow:5000; desde el host:
# http://localhost:5001). Sin esa variable, cae al modo local con SQLite.
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "sdss17-xgboost")
MLFLOW_DATABASE = PROJECT_ROOT / "mlflow.db"
MLFLOW_ARTIFACTS = PROJECT_ROOT / "mlartifacts"
MLFLOW_LOCAL_URI = f"sqlite:///{MLFLOW_DATABASE.as_posix()}"
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", MLFLOW_LOCAL_URI)

# Model Registry: nombre del modelo registrado y alias del modelo en producción.
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "sdss17_xgboost")
CHAMPION_ALIAS = "champion"
CHALLENGER_ALIAS = "challenger"

# Carpeta donde el pipeline deja copias locales (models/ y outputs/).
# En los contenedores de Airflow /opt/project no tiene permisos de escritura,
# así que docker-compose la apunta a /tmp/sdss17.
LOCAL_ARTIFACTS_DIR = Path(os.getenv("SDSS17_LOCAL_ARTIFACTS_DIR", PROJECT_ROOT))
TRANSFORMATIONS = {
    "color_features": {f"{a}_{b}": f"{a} - {b}" for a, b in COLOR_PAIRS},
    "signed_log_redshift": "sign(redshift) * log1p(abs(redshift))",
    "sentinel_rule": "drop rows where any band equals -9999",
    "constant_column_rule": "drop rerun_ID",
    "dropped_source_column": "obj_ID (truncated in source dataset)",
}
