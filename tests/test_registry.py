"""MLflow model logging, Model Registry aliases and loading by alias.

Uses a temporary local MLflow store; no server or network needed.
"""
import importlib

import mlflow
import numpy as np
import pytest


@pytest.fixture
def local_mlflow(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    import src.config as config
    import src.models.registry as registry
    import src.pipelines.training_pipeline as pipeline

    importlib.reload(config)
    importlib.reload(pipeline)
    importlib.reload(registry)
    monkeypatch.setattr(pipeline, "MLFLOW_ARTIFACTS", tmp_path / "mlartifacts")
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    experiment = mlflow.create_experiment(
        "test-registry", artifact_location=(tmp_path / "mlartifacts").as_uri()
    )
    mlflow.set_experiment(experiment_id=experiment)
    yield pipeline, registry
    monkeypatch.undo()
    importlib.reload(config)
    importlib.reload(pipeline)
    importlib.reload(registry)


def _log_run(pipeline, model, X, f1):
    with mlflow.start_run() as run:
        mlflow.log_metric("f1_macro", f1)
        info = pipeline.log_mlflow_model(model, X)
    return info.model_uri, run.info.run_id


def test_champion_alias_moves_only_when_f1_improves(local_mlflow, tiny_trained_model):
    pipeline, registry = local_mlflow
    model, X = tiny_trained_model

    first = registry.register_and_promote(*_log_run(pipeline, model, X, 0.90), 0.90, name="m")
    worse = registry.register_and_promote(*_log_run(pipeline, model, X, 0.80), 0.80, name="m")
    better = registry.register_and_promote(*_log_run(pipeline, model, X, 0.95), 0.95, name="m")

    assert (first["version"], first["alias"]) == (1, "champion")
    assert (worse["version"], worse["alias"]) == (2, "challenger")
    assert (better["version"], better["alias"]) == (3, "champion")
    assert better["previous_champion_f1"] == pytest.approx(0.90)


def test_champion_loads_and_predicts_like_original(local_mlflow, tiny_trained_model):
    pipeline, registry = local_mlflow
    model, X = tiny_trained_model
    registry.register_and_promote(*_log_run(pipeline, model, X, 0.9), 0.9, name="m")

    loaded = registry.load_champion(name="m")
    np.testing.assert_array_equal(loaded.predict(X), model.predict(X))


def test_registering_same_run_twice_reuses_version(local_mlflow, tiny_trained_model):
    pipeline, registry = local_mlflow
    model, X = tiny_trained_model
    uri, run_id = _log_run(pipeline, model, X, 0.9)

    first = registry.register_and_promote(uri, run_id, 0.9, name="m")
    retry = registry.register_and_promote(uri, run_id, 0.9, name="m")

    assert first["version"] == retry["version"] == 1
    assert retry["alias"] == "champion"


def test_sample_model_never_becomes_champion(local_mlflow, tiny_trained_model):
    pipeline, registry = local_mlflow
    model, X = tiny_trained_model

    sample = registry.register_and_promote(
        *_log_run(pipeline, model, X, 0.99), 0.99, name="m", full_training=False
    )
    full = registry.register_and_promote(*_log_run(pipeline, model, X, 0.90), 0.90, name="m")

    assert sample["alias"] == "challenger"
    assert full["alias"] == "champion"


def test_full_model_replaces_champion_without_full_training_tag(local_mlflow, tiny_trained_model):
    pipeline, registry = local_mlflow
    model, X = tiny_trained_model
    legacy = registry.register_and_promote(*_log_run(pipeline, model, X, 0.99), 0.99, name="m")
    client = registry._client()
    client.delete_model_version_tag("m", str(legacy["version"]), "full_training")

    full = registry.register_and_promote(*_log_run(pipeline, model, X, 0.90), 0.90, name="m")

    assert full["alias"] == "champion"
    assert full["previous_champion_f1"] is None


def test_promoted_version_loses_challenger_alias(local_mlflow, tiny_trained_model):
    pipeline, registry = local_mlflow
    model, X = tiny_trained_model
    registry.register_and_promote(*_log_run(pipeline, model, X, 0.95), 0.95, name="m")
    uri, run_id = _log_run(pipeline, model, X, 0.90)
    assert registry.register_and_promote(uri, run_id, 0.90, name="m")["alias"] == "challenger"

    client = registry._client()
    client.set_model_version_tag("m", "1", "full_training", "false")  # old champion no longer valid
    promoted = registry.register_and_promote(uri, run_id, 0.90, name="m")

    assert promoted["alias"] == "champion"
    assert client.get_model_version("m", "2").aliases == ["champion"]
