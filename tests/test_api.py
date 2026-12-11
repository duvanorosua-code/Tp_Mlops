"""FastAPI service: validation, error handling and prediction with the champion.

The service lives in dockerfiles/fastapi/app.py (it is not part of src/).
The last test registers a tiny model in a temporary MLflow store and loads it
through the same ``models:/...@champion`` URI the container uses.
"""
import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

APP_PATH = Path(__file__).resolve().parents[1] / "dockerfiles" / "fastapi" / "app.py"

OBSERVATION = {"u": 23.87882, "g": 22.2753, "r": 20.39501,
               "i": 19.16573, "z": 18.79371, "redshift": 0.6347936}


def _load_app_module():
    spec = importlib.util.spec_from_file_location("sdss17_api", APP_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeModel:
    def predict(self, frame):
        assert list(frame.columns) == ["u", "g", "r", "i", "z", "redshift"]
        return [2] * len(frame)


@pytest.fixture
def api_with_fake_model(monkeypatch):
    api = _load_app_module()
    info = {"name": "sdss17_xgboost", "alias": "champion", "version": 7,
            "run_id": "abc", "f1_macro": "0.97", "full_training": "true"}
    monkeypatch.setattr(api, "load_champion", lambda: (FakeModel(), info))
    with TestClient(api.app) as client:
        yield client


@pytest.fixture
def api_without_model(monkeypatch):
    api = _load_app_module()

    def fail():
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr(api, "load_champion", fail)
    with TestClient(api.app) as client:
        yield client


def test_health_reports_loaded_model(api_with_fake_model):
    body = api_with_fake_model.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_predict_returns_class_names(api_with_fake_model):
    response = api_with_fake_model.post(
        "/predict", json={"observations": [OBSERVATION, OBSERVATION]}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == 7
    assert body["predictions"] == [{"class_id": 2, "class_name": "STAR"}] * 2


@pytest.mark.parametrize("bad", [
    {k: v for k, v in OBSERVATION.items() if k != "redshift"},  # missing column
    {**OBSERVATION, "u": -9999},                                 # sentinel value
    {**OBSERVATION, "g": "abc"},                                 # not a number
])
def test_predict_rejects_invalid_input(api_with_fake_model, bad):
    response = api_with_fake_model.post("/predict", json={"observations": [bad]})
    assert response.status_code == 422


def test_predict_rejects_empty_batch(api_with_fake_model):
    assert api_with_fake_model.post("/predict", json={"observations": []}).status_code == 422


def test_service_starts_without_model_and_returns_503(api_without_model):
    health = api_without_model.get("/health").json()
    assert health["model_loaded"] is False and "registry unavailable" in health["error"]
    response = api_without_model.post("/predict", json={"observations": [OBSERVATION]})
    assert response.status_code == 503


def test_predicts_with_champion_from_mlflow_registry(local_mlflow, tiny_trained_model):
    """End to end: register a model, then the API loads models:/...@champion."""
    pipeline, registry = local_mlflow
    model, X = tiny_trained_model
    import mlflow

    with mlflow.start_run() as run:
        mlflow.log_metric("f1_macro", 0.9)
        info = pipeline.log_mlflow_model(model, X)
    registry.register_and_promote(info.model_uri, run.info.run_id, 0.9)

    api = _load_app_module()
    with TestClient(api.app) as client:
        assert client.get("/model").json()["version"] == 1
        rows = X.head(3).to_dict(orient="records")
        rows = [{k: abs(v) + 1 if k != "redshift" else v for k, v in r.items()} for r in rows]
        response = client.post("/predict", json={"observations": rows})
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 3
