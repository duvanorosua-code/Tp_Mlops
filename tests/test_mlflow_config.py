"""MLflow configuration: tracking URI comes from the environment."""
import importlib

import src.config as config
import src.pipelines.training_pipeline as pipeline


def _reload(monkeypatch, **env):
    for key in ("MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_NAME"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    importlib.reload(config)
    importlib.reload(pipeline)


def test_defaults_to_local_sqlite(monkeypatch):
    _reload(monkeypatch)
    assert config.MLFLOW_TRACKING_URI == config.MLFLOW_LOCAL_URI
    assert pipeline.is_local_tracking()


def test_uses_tracking_server_from_env(monkeypatch):
    _reload(monkeypatch, MLFLOW_TRACKING_URI="http://mlflow:5000",
            MLFLOW_EXPERIMENT_NAME="exp-test")
    assert config.MLFLOW_TRACKING_URI == "http://mlflow:5000"
    assert config.MLFLOW_EXPERIMENT_NAME == "exp-test"
    assert not pipeline.is_local_tracking()


def teardown_module():
    importlib.reload(config)
    importlib.reload(pipeline)
