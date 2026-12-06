"""MLflow Model Registry: register new versions and manage the champion alias.

Policy (champion / challenger):
- Every trained model becomes a new version of REGISTERED_MODEL_NAME.
- If there is no champion yet, or the new version's F1 macro is greater than
  or equal to the champion's, the new version takes the ``champion`` alias.
- Otherwise it gets the ``challenger`` alias and the champion stays.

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
    """Return the champion's F1 macro, or None if there is no champion yet."""
    try:
        champion = client.get_model_version_by_alias(name, CHAMPION_ALIAS)
    except MlflowException:
        return None
    return client.get_run(champion.run_id).data.metrics.get(METRIC)


def register_and_promote(
    model_uri: str,
    run_id: str,
    f1_macro: float,
    name: str = REGISTERED_MODEL_NAME,
) -> dict[str, Any]:
    """Register a model version and assign the champion or challenger alias."""
    client = _client()
    champion_f1 = get_champion_f1(client, name)

    version = mlflow.register_model(model_uri, name)
    client.set_model_version_tag(name, version.version, METRIC, f"{f1_macro:.6f}")
    client.set_model_version_tag(name, version.version, "run_id", run_id)

    promoted = champion_f1 is None or f1_macro >= champion_f1
    alias = CHAMPION_ALIAS if promoted else CHALLENGER_ALIAS
    client.set_registered_model_alias(name, alias, version.version)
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
    }


def load_champion(name: str = REGISTERED_MODEL_NAME):
    """Load the current champion as a sklearn pipeline."""
    _client()
    return mlflow.sklearn.load_model(f"models:/{name}@{CHAMPION_ALIAS}")
