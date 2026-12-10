"""DAG de entrenamiento del clasificador SDSS17 (GALAXY / QSO / STAR).

Es una capa fina sobre el código de src/: cada tarea llama a funciones que ya
existen y que también se pueden correr sin Airflow.

Flujo:
    extract_raw_data  -> descarga el CSV de Kaggle y lo guarda en s3://data/raw/
    clean_data        -> aplica la limpieza del notebook y guarda s3://data/processed/
    train_and_log     -> entrena XGBoost, evalúa y registra el run en MLflow
    register_model    -> registra el modelo en el Model Registry. Solo un modelo
                         entrenado con todos los datos y con F1 macro mayor o
                         igual al actual pasa a ser `champion`

Entre tareas solo viajan rutas de S3 (XCom), nunca DataFrames.
"""
from datetime import datetime, timedelta

from airflow.sdk import Param, Variable, dag, get_current_context, task

RAW_KEY = "raw/star_classification.csv"
CLEAN_KEY = "processed/sdss17_clean.csv"

default_args = {
    "owner": "equipo-sdss17",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
}


@dag(
    dag_id="sdss17_training",
    description="ETL a MinIO, entrenamiento de XGBoost, tracking y Model Registry en MLflow",
    doc_md=__doc__,
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    default_args=default_args,
    params={
        "sample_size": Param(
            None,
            type=["null", "integer"],
            minimum=300,
            description=(
                "Vacío = entrenar con todos los datos (modelo final). "
                "Un número = muestra estratificada para pruebas rápidas."
            ),
        ),
    },
    tags=["sdss17", "training", "mlflow", "model-registry"],
)
def sdss17_training():

    @task
    def extract_raw_data() -> str:
        """Descarga el dataset (caché de KaggleHub) y lo sube al data lake."""
        from src.data.data_loader import load_data
        from src.data.storage import upload_dataframe

        bucket = Variable.get("data_bucket", default="data")
        raw = load_data()
        upload_dataframe(raw, bucket, RAW_KEY)
        return RAW_KEY

    @task
    def clean_data(raw_key: str) -> str:
        """Limpia los datos crudos y guarda la versión procesada."""
        from src.data.storage import read_dataframe, upload_dataframe
        from src.features.preprocessing import clean_data as clean

        bucket = Variable.get("data_bucket", default="data")
        cleaned = clean(read_dataframe(bucket, raw_key))
        print(f"Clases tras la limpieza:\n{cleaned['class'].value_counts()}")
        upload_dataframe(cleaned, bucket, CLEAN_KEY)
        return CLEAN_KEY

    @task
    def train_and_log(clean_key: str) -> dict:
        """Entrena y evalúa XGBoost; registra parámetros, métricas y artefactos en MLflow."""
        from src.data.storage import read_dataframe
        from src.pipelines.training_pipeline import run_training_pipeline

        context = get_current_context()
        bucket = Variable.get("data_bucket", default="data")
        raw_size = context["params"].get("sample_size")
        sample_size = int(raw_size) if raw_size else None

        result = run_training_pipeline(
            sample_size=sample_size,
            cleaned_data=read_dataframe(bucket, clean_key),
            tags={
                "orchestrator": "airflow",
                "airflow_dag_id": context["dag"].dag_id,
                "airflow_run_id": context["run_id"],
                "training_data": f"s3://{bucket}/{clean_key}",
            },
        )
        summary = {
            "run_id": result["run_id"],
            "model_uri": result["model_uri"],
            "sample_size": result["sample_size"],
            "full_training": sample_size is None,
            "accuracy": result["accuracy"],
            "f1_macro": result["f1_macro"],
        }
        print(f"Resultado: {summary}")
        return summary

    @task
    def register_model(summary: dict) -> dict:
        """Registra una nueva versión y decide si pasa a ser `champion`."""
        from src.models.registry import register_and_promote

        name = Variable.get("registered_model_name", default="sdss17_xgboost")
        result = register_and_promote(
            summary["model_uri"],
            summary["run_id"],
            summary["f1_macro"],
            name=name,
            full_training=summary["full_training"],
        )
        print(f"Model Registry: {result}")
        return result

    register_model(train_and_log(clean_data(extract_raw_data())))


sdss17_training()
