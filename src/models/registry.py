"""MLflow Model Registry: register new versions and manage the champion alias.

Policy (champion / challenger):
- Every trained model becomes a new version of REGISTERED_MODEL_NAME.
- If there is no champion yet, or the new version's F1 macro is greater than
  or equal to the champion's, the new version takes the ``champion`` alias.
- Otherwise it gets the ``challenger`` alias and the champion stays.
- Models trained on a sample (quick tests) are never promoted: only a model
  trained on the full dataset can become champion.
- Registration is idempotent: if the run was already registered (e.g. the
  Airflow task was retried or re-run), the existing version is reused.

Note: F1 values are only strictly comparable when both runs were evaluated
on the same holdout (same data and sample size). The training metadata in
each run records the sample size used.
"""
import logging
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from src.config import (
    CHALLENGER_ALIAS, CHAMPION_ALIAS, MLFLOW_TRACKING_URI, REGISTERED_MODEL_NAME,
)

LOGGER = logging.getLogger(__name__)
METRIC = "f1_macro"


def _client() -> MlflowClient:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    return MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)


def get_champion_f1(client: MlflowClient, name: str = REGISTERED_MODEL_NAME) -> float | None:
    """Return the champion's F1 macro, or None if there is no valid champion.

    A champion not tagged ``full_training=true`` (e.g. registered before this
    rule existed, or trained on a sample) is not a valid reference: its F1 was
    measured on a different holdout, so any full-data model replaces it.
    """
    try:
        champion = client.get_model_version_by_alias(name, CHAMPION_ALIAS)
    except MlflowException:
        return None
    if champion.tags.get("full_training") != "true":
        LOGGER.info("Champion v%s was not trained on the full dataset; it will be replaced",
                    champion.version)
        return None
    return client.get_run(champion.run_id).data.metrics.get(METRIC)


def find_version_for_run(client: MlflowClient, name: str, run_id: str):
    """Return the registered version created from ``run_id``, if any."""
    try:
        versions = client.search_model_versions(f"name='{name}'")
    except MlflowException:
        return None
    matches = [v for v in versions if v.run_id == run_id]
    return min(matches, key=lambda v: int(v.version)) if matches else None


def register_model_version(
    model_uri: str,
    run_id: str,
    name: str = REGISTERED_MODEL_NAME,
    tags: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Register/reuse one model version without reading or changing aliases."""
    client = _client()
    version = find_version_for_run(client, name, run_id)
    if version is None:
        version = mlflow.register_model(model_uri, name)
    version_number = str(version.version)
    for key, value in {"run_id": run_id, **(tags or {})}.items():
        client.set_model_version_tag(name, version_number, key, str(value))
    return {"name": name, "version": int(version_number), "run_id": run_id,
            "tags": {"run_id": run_id, **(tags or {})}}


def _drop_stale_challenger(client: MlflowClient, name: str, version: str) -> None:
    """A version promoted to champion must not keep the challenger alias."""
    try:
        challenger = client.get_model_version_by_alias(name, CHALLENGER_ALIAS)
    except MlflowException:
        return
    if str(challenger.version) == str(version):
        client.delete_registered_model_alias(name, CHALLENGER_ALIAS)
        LOGGER.info("Removed alias '%s' from %s v%s", CHALLENGER_ALIAS, name, version)


def register_and_promote(
    model_uri: str,
    run_id: str,
    f1_macro: float,
    name: str = REGISTERED_MODEL_NAME,
    full_training: bool = True,
) -> dict[str, Any]:
    """Register a model version and assign the champion or challenger alias."""
    client = _client()
    champion_f1 = get_champion_f1(client, name)

    version = find_version_for_run(client, name, run_id)
    if version is not None:
        LOGGER.info("Run %s already registered as %s v%s; reusing it", run_id, name, version.version)
    else:
        version = mlflow.register_model(model_uri, name)
        client.set_model_version_tag(name, version.version, METRIC, f"{f1_macro:.6f}")
        client.set_model_version_tag(name, version.version, "run_id", run_id)
        client.set_model_version_tag(name, version.version, "full_training", str(full_training).lower())

    promoted = full_training and (champion_f1 is None or f1_macro >= champion_f1)
    alias = CHAMPION_ALIAS if promoted else CHALLENGER_ALIAS
    client.set_registered_model_alias(name, alias, version.version)
    if promoted:
        _drop_stale_challenger(client, name, version.version)
    LOGGER.info(
        "Registered %s v%s (F1=%.6f; champion F1 before=%s) -> alias '%s'",
        name, version.version, f1_macro, champion_f1, alias,
    )
    return {
        "name": name,
        "version": int(version.version),
        "alias": alias,
        "f1_macro": f1_macro,
        "previous_champion_f1": champion_f1,
        "full_training": full_training,
    }


def load_champion(name: str = REGISTERED_MODEL_NAME):
    """Load the current champion as a sklearn pipeline."""
    _client()
    return mlflow.sklearn.load_model(f"models:/{name}@{CHAMPION_ALIAS}")
