"""Local training pipeline orchestration and MLflow tracking."""
import json
import logging
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from src.config import (
    BASELINE_HYPERPARAMETERS, CHALLENGER_HYPERPARAMETERS, CLASS_MAPPING,
    COMPARISON_SAMPLE_SIZE, FEATURES, LOCAL_ARTIFACTS_DIR, MLFLOW_ARTIFACTS,
    MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URI, MODEL_HYPERPARAMETERS,
    PROJECT_ROOT, RANDOM_STATE, TEST_SIZE, TRANSFORMATIONS, VALIDATION_SAMPLE_SIZE,
)
from src.data.data_loader import load_data
from src.evaluation.evaluate import evaluate_model
from src.features.preprocessing import (
    DataSplit, clean_data, fingerprint_data_split, prepare_sample,
)
from src.models.artifacts import build_artifact_bundle, save_artifacts
from src.models.train import train_model

LOGGER = logging.getLogger(__name__)


def is_local_tracking(uri: str = MLFLOW_TRACKING_URI) -> bool:
    """True when MLflow uses the local SQLite store instead of a tracking server."""
    return uri.startswith("sqlite:")


def configure_mlflow() -> str:
    """Point MLflow to the tracking server (or local SQLite) and set the experiment.

    With a remote server the artifact location is decided by the server
    (s3://mlflow in MinIO). In local mode artifacts go to ./mlartifacts.
    """
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    if mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME) is None:
        if is_local_tracking():
            MLFLOW_ARTIFACTS.mkdir(parents=True, exist_ok=True)
            mlflow.create_experiment(
                MLFLOW_EXPERIMENT_NAME,
                artifact_location=MLFLOW_ARTIFACTS.as_uri(),
            )
        else:
            mlflow.create_experiment(MLFLOW_EXPERIMENT_NAME)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    LOGGER.info("MLflow %s | tracking URI: %s | experiment: %s",
                mlflow.__version__, MLFLOW_TRACKING_URI, MLFLOW_EXPERIMENT_NAME)
    return MLFLOW_TRACKING_URI


def _log_active_run(
    results: dict[str, Any],
    metadata: dict[str, Any],
    model_path: Path,
    metadata_path: Path,
    results_path: Path,
    hyperparameters: Mapping[str, Any],
    model_role: str | None = None,
    comparison_id: str | None = None,
    split_fingerprint: str | None = None,
) -> None:
    """Log run parameters, scores, confusion matrix, and persisted bundle."""
    params = {key: str(value) for key, value in hyperparameters.items()}
    params.update({
        "sample_size": str(metadata["sample_size"]),
        "train_size": str(metadata["train_size"]),
        "test_size": str(metadata["test_size"]),
        "features": json.dumps(FEATURES, ensure_ascii=False),
        "class_mapping": json.dumps(CLASS_MAPPING, ensure_ascii=False, sort_keys=True),
    })
    if model_role:
        params["model_role"] = model_role
    if comparison_id:
        params["comparison_id"] = comparison_id
    if split_fingerprint:
        params["data_split_fingerprint"] = split_fingerprint
    mlflow.log_params(params)
    mlflow.set_tags({
        "model": "XGBClassifier",
        "dataset": metadata["dataset_id"],
        "execution_type": metadata["execution_type"],
        "validation_only": str(metadata["execution_type"] != "full_training").lower(),
        **({"model_role": model_role} if model_role else {}),
        **({"comparison_id": comparison_id} if comparison_id else {}),
        **({"data_split_fingerprint": split_fingerprint} if split_fingerprint else {}),
    })
    mlflow.log_metrics({"accuracy": results["accuracy"], "f1_macro": results["f1_macro"]})
    mlflow.log_dict({
        "labels": results["confusion_matrix_labels"],
        "matrix": results["confusion_matrix"],
    }, "evaluation/confusion_matrix.json")
    mlflow.log_artifact(str(model_path), artifact_path="joblib_model")
    mlflow.log_artifact(str(metadata_path), artifact_path="metadata")
    mlflow.log_artifact(str(results_path), artifact_path="evaluation")


SKOPS_TRUSTED_TYPES = [
    "src.features.preprocessing.AstronomyFeatureTransformer",
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBClassifier",
]


def log_mlflow_model(model, X_example: pd.DataFrame):
    """Log the sklearn pipeline as an MLflow model (needed for the Model Registry).

    The signature documents the six raw input columns. ``code_paths`` packs
    src/ inside the model so AstronomyFeatureTransformer can be unpickled by
    any service (FastAPI, Airflow) that loads the model from MLflow.
    MLflow 3 serializes sklearn models with skops, which only loads types
    declared as trusted: our transformer and the XGBoost classes.
    """
    example = X_example.head(5)
    signature = infer_signature(example, model.predict(example))
    return mlflow.sklearn.log_model(
        sk_model=model,
        name="model",
        signature=signature,
        input_example=example,
        code_paths=[str(PROJECT_ROOT / "src")],
        skops_trusted_types=SKOPS_TRUSTED_TYPES,
    )


def run_training_pipeline(
    sample_size: int | None = VALIDATION_SAMPLE_SIZE,
    cleaned_data: pd.DataFrame | None = None,
    tags: dict[str, str] | None = None,
    hyperparameters: Mapping[str, Any] | None = None,
    model_role: str | None = None,
    comparison_id: str | None = None,
    data_split: DataSplit | None = None,
) -> dict[str, Any]:
    """Train, evaluate and log one run; every invocation creates a fresh MLflow run.

    If ``cleaned_data`` is given (e.g. read from the data lake by the Airflow
    DAG), loading and cleaning are skipped. ``data_split`` allows paired runs
    to reuse exactly the same prepared train/test partitions. ``tags`` are
    added to the run.
    ``sample_size=None`` trains on the full cleaned dataset (final model).
    """
    if model_role not in (None, "baseline", "challenger"):
        raise ValueError("model_role must be 'baseline', 'challenger', or None")
    if (model_role is None) != (comparison_id is None):
        raise ValueError("model_role and comparison_id must be provided together")

    effective_hyperparameters = dict(MODEL_HYPERPARAMETERS)
    if hyperparameters is not None:
        effective_hyperparameters.update(hyperparameters)
    effective_sample_size = (
        data_split.sample_size if data_split is not None else sample_size
    )

    configure_mlflow()
    run_name = (
        f"sdss17-xgb-{model_role + '-' if model_role else ''}"
        f"{'full' if effective_sample_size is None else 'sample'}-"
        f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-"
        f"{uuid.uuid4().hex[:8]}"
    )
    LOGGER.info("Starting training pipeline: %s", run_name)

    with mlflow.start_run(run_name=run_name) as active_run:
        run_id = active_run.info.run_id
        if cleaned_data is None:
            cleaned_data = clean_data(load_data())
        if data_split is None:
            split = prepare_sample(cleaned_data, sample_size=effective_sample_size)
        else:
            split = data_split
        split_fingerprint = fingerprint_data_split(split)

        LOGGER.info("Training XGBoost role=%s on %d rows", model_role or "default", len(split.X_train))
        model = train_model(
            split.X_train, split.y_train, hyperparameters=effective_hyperparameters
        )
        results = evaluate_model(model, split.X_test, split.y_test)

        metadata = {
            "run_id": run_id,
            "run_name": run_name,
            "execution_type": (
                "full_training"
                if effective_sample_size is None else "technical_validation_sample"
            ),
            "dataset_id": "fedesoriano/stellar-classification-dataset-sdss17",
            "sample_size": split.sample_size,
            "train_size": len(split.X_train),
            "test_size": len(split.X_test),
            "test_fraction": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "features": list(FEATURES),
            "class_mapping": dict(CLASS_MAPPING),
            "hyperparameters": effective_hyperparameters,
            "effective_hyperparameters": effective_hyperparameters,
            "model_role": model_role,
            "comparison_id": comparison_id,
            "data_split_fingerprint": split_fingerprint,
            "transformations": TRANSFORMATIONS,
            "metrics_note": (
                "Holdout evaluation on a stratified 20% split of the data used in this run."
            ),
        }
        bundle = build_artifact_bundle(
            model, metadata, hyperparameters=effective_hyperparameters
        )
        models_dir = LOCAL_ARTIFACTS_DIR / "models"
        outputs_dir = LOCAL_ARTIFACTS_DIR / "outputs"
        model_path = models_dir / f"xgboost_{run_id}.joblib"
        metadata_path = models_dir / f"xgboost_{run_id}_metadata.json"
        results_path = outputs_dir / f"validation_{run_id}.json"
        save_artifacts(bundle, model_path, metadata_path)
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(
            json.dumps({**results, "metadata": metadata}, indent=2,
                       ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        _log_active_run(
            results, metadata, model_path, metadata_path, results_path,
            hyperparameters=effective_hyperparameters,
            model_role=model_role,
            comparison_id=comparison_id,
            split_fingerprint=split_fingerprint,
        )
        if tags:
            reserved_tags = {
                key: value for key, value in {
                    "model_role": model_role,
                    "comparison_id": comparison_id,
                    "data_split_fingerprint": split_fingerprint,
                }.items() if value is not None
            }
            mlflow.set_tags({**tags, **reserved_tags})
        model_info = log_mlflow_model(model, split.X_test)
        LOGGER.info("Saved model and evaluation artifacts for run %s", run_id)

    final = {
        **results,
        "run_id": run_id,
        "run_name": run_name,
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "results_path": str(results_path),
        "model_uri": model_info.model_uri,
        "sample_size": split.sample_size,
        "tracking_uri": MLFLOW_TRACKING_URI,
        "model_role": model_role,
        "comparison_id": comparison_id,
        "data_split_fingerprint": split_fingerprint,
        "hyperparameters": effective_hyperparameters,
    }
    LOGGER.info("Pipeline completed successfully; MLflow run_id=%s", run_id)
    return final


def run_training_comparison(
    cleaned_data: pd.DataFrame,
    data_split: DataSplit,
    comparison_id: str,
    tags: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Train baseline and challenger sequentially against one shared split."""
    if data_split.sample_size != COMPARISON_SAMPLE_SIZE:
        raise ValueError(
            f"Comparison requires exactly {COMPARISON_SAMPLE_SIZE} rows; "
            f"got {data_split.sample_size}"
        )
    common_tags = {**(tags or {}), "comparison_id": comparison_id}
    runs = []
    for role, parameters in (
        ("baseline", BASELINE_HYPERPARAMETERS),
        ("challenger", CHALLENGER_HYPERPARAMETERS),
    ):
        runs.append(run_training_pipeline(
            sample_size=COMPARISON_SAMPLE_SIZE,
            cleaned_data=cleaned_data,
            data_split=data_split,
            hyperparameters=parameters,
            model_role=role,
            comparison_id=comparison_id,
            tags=common_tags,
        ))
    fingerprints = {run["data_split_fingerprint"] for run in runs}
    if len(fingerprints) != 1:
        raise RuntimeError("Paired training runs used different data split fingerprints")
    return runs


def get_mlflow_client() -> MlflowClient:
    """Return a client configured for the active tracking store."""
    configure_mlflow()
    return MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
