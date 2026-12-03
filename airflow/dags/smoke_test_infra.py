"""DAG de verificación de infraestructura (paso 1).

Comprueba que, desde un worker de Airflow:
1. se puede importar el código del proyecto (src/),
2. MLflow responde en la red de Docker,
3. MinIO responde y existen los buckets `data` y `mlflow`.

No entrena nada. Se dispara a mano desde la UI.
"""
from datetime import datetime

from airflow.sdk import dag, task


@dag(
    dag_id="smoke_test_infra",
    description="Verifica conexión con src/, MLflow y MinIO",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["sdss17", "infra"],
)
def smoke_test_infra():

    @task
    def check_project_code() -> list[str]:
        from src.config import FEATURES, RAW_FEATURES

        print(f"Features crudas: {RAW_FEATURES}")
        print(f"Features del modelo: {FEATURES}")
        return FEATURES

    @task
    def check_mlflow() -> str:
        import os

        import mlflow

        uri = os.environ["MLFLOW_TRACKING_URI"]
        mlflow.set_tracking_uri(uri)
        experiments = mlflow.search_experiments()
        print(f"MLflow {mlflow.__version__} en {uri}: {len(experiments)} experimento(s)")
        return uri

    @task
    def check_minio() -> list[str]:
        import boto3

        s3 = boto3.client("s3")  # endpoint y credenciales salen de variables de entorno
        buckets = [b["Name"] for b in s3.list_buckets()["Buckets"]]
        print(f"Buckets en MinIO: {buckets}")
        missing = {"data", "mlflow"} - set(buckets)
        if missing:
            raise RuntimeError(f"Faltan buckets: {missing}")
        return buckets

    [check_project_code(), check_mlflow(), check_minio()]


smoke_test_infra()
