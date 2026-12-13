"""Paired BASELINE vs CHALLENGER XGBoost comparison without alias promotion."""
import uuid
from datetime import datetime, timedelta

from airflow.sdk import Variable, dag, get_current_context, task

from src.config import COMPARISON_SAMPLE_SIZE, RANDOM_STATE, REGISTERED_MODEL_NAME


default_args = {"owner": "equipo-sdss17", "retries": 1,
                "retry_delay": timedelta(minutes=2)}


@dag(
    dag_id="sdss17_comparison",
    description="Entrena BASELINE y CHALLENGER sobre el mismo split sin promover aliases",
    schedule=None,
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    max_active_tasks=1,
    default_args=default_args,
    tags=["sdss17", "comparison", "mlflow", "model-registry"],
)
def sdss17_comparison():
    @task
    def extract_raw_data() -> dict[str, str]:
        from src.data.data_loader import load_data
        from src.data.storage import upload_dataframe

        context = get_current_context()
        comparison_id = uuid.uuid5(uuid.NAMESPACE_URL, context["run_id"]).hex
        bucket = Variable.get("data_bucket", default="data")
        raw_key = f"comparisons/{comparison_id}/raw/star_classification.csv"
        upload_dataframe(load_data(), bucket, raw_key)
        return {"comparison_id": comparison_id, "bucket": bucket, "raw_key": raw_key}

    @task
    def clean_data(source: dict[str, str]) -> dict[str, str]:
        from src.data.storage import read_dataframe, upload_dataframe
        from src.features.preprocessing import clean_data as clean

        cleaned = clean(read_dataframe(source["bucket"], source["raw_key"]))
        clean_key = (
            f"comparisons/{source['comparison_id']}/processed/sdss17_clean.csv"
        )
        upload_dataframe(cleaned, source["bucket"], clean_key)
        return {**source, "clean_key": clean_key}

    @task
    def train_both_models(source: dict[str, str]) -> list[dict]:
        from src.data.storage import read_dataframe
        from src.features.preprocessing import prepare_sample
        from src.pipelines.training_pipeline import run_training_comparison

        cleaned = read_dataframe(source["bucket"], source["clean_key"])
        split = prepare_sample(
            cleaned, sample_size=COMPARISON_SAMPLE_SIZE, random_state=RANDOM_STATE
        )
        return run_training_comparison(
            cleaned_data=cleaned,
            data_split=split,
            comparison_id=source["comparison_id"],
            tags={
                "orchestrator": "airflow",
                "airflow_dag_id": get_current_context()["dag"].dag_id,
                "airflow_run_id": get_current_context()["run_id"],
                "training_data": f"s3://{source['bucket']}/{source['clean_key']}",
            },
        )

    @task
    def register_versions(runs: list[dict]) -> list[dict]:
        from src.models.registry import register_model_version

        registered = []
        for run in runs:
            registered.append(register_model_version(
                model_uri=run["model_uri"],
                run_id=run["run_id"],
                name=Variable.get("registered_model_name", default=REGISTERED_MODEL_NAME),
                tags={
                    "model_role": run["model_role"],
                    "comparison_id": run["comparison_id"],
                    "data_split_fingerprint": run["data_split_fingerprint"],
                },
            ))
        return registered

    register_versions(train_both_models(clean_data(extract_raw_data())))


sdss17_comparison()
