"""Mock-only tests for paired training metadata and alias-safe registration."""
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd

from src import config
from src.features.preprocessing import DataSplit, fingerprint_data_split
from src.pipelines import training_pipeline as pipeline
from src.models import registry


def _split(sample_size: int = config.COMPARISON_SAMPLE_SIZE) -> DataSplit:
    X_train = pd.DataFrame({"u": [1.0, 2.0], "g": [0.5, 1.5]}, index=[10, 11])
    X_test = pd.DataFrame({"u": [3.0], "g": [2.5]}, index=[12])
    y_train = pd.Series([0, 1], index=X_train.index, name="class_encoded")
    y_test = pd.Series([2], index=X_test.index, name="class_encoded")
    return DataSplit(X_train, X_test, y_train, y_test,
                     dict(config.CLASS_MAPPING), sample_size)


def test_comparison_reuses_split_and_distinct_effective_configs(monkeypatch):
    split = _split()
    observed = []

    def fake_run(**kwargs):
        observed.append(kwargs)
        return {
            "run_id": kwargs["model_role"],
            "model_uri": f"runs:/{kwargs['model_role']}/model",
            "model_role": kwargs["model_role"],
            "comparison_id": kwargs["comparison_id"],
            "data_split_fingerprint": fingerprint_data_split(kwargs["data_split"]),
        }

    monkeypatch.setattr(pipeline, "run_training_pipeline", fake_run)
    results = pipeline.run_training_comparison(
        cleaned_data=pd.DataFrame(), data_split=split, comparison_id="cmp-123"
    )

    assert [call["model_role"] for call in observed] == ["baseline", "challenger"]
    assert all(call["data_split"] is split for call in observed)
    assert observed[0]["hyperparameters"] != observed[1]["hyperparameters"]
    assert {
        key: observed[0]["hyperparameters"][key]
        for key in ("n_estimators", "max_depth", "learning_rate", "min_child_weight",
                    "subsample", "colsample_bytree", "reg_lambda")
    } == {
        "n_estimators": 100, "max_depth": 3, "learning_rate": 0.1,
        "min_child_weight": 1, "subsample": 1.0,
        "colsample_bytree": 1.0, "reg_lambda": 1.0,
    }
    assert observed[1]["hyperparameters"] == {
        **config.MODEL_HYPERPARAMETERS, "n_jobs": 1
    }
    for call in observed:
        params = call["hyperparameters"]
        assert params["n_jobs"] == 1
        assert params["random_state"] == config.RANDOM_STATE
        assert params["eval_metric"] == "mlogloss"
        assert params["tree_method"] == "hist"
        assert call["comparison_id"] == "cmp-123"
    assert results[0]["data_split_fingerprint"] == results[1]["data_split_fingerprint"]


def test_split_fingerprint_changes_when_partition_data_changes():
    original = _split()
    changed_X = original.X_train.copy()
    changed_X.iloc[0, 0] += 1
    changed = DataSplit(changed_X, original.X_test, original.y_train,
                       original.y_test, original.class_mapping, original.sample_size)

    assert fingerprint_data_split(original) == fingerprint_data_split(original)
    assert fingerprint_data_split(original) != fingerprint_data_split(changed)


def test_mlflow_logs_effective_parameters_roles_and_comparison(monkeypatch, tmp_path):
    log_params = Mock()
    set_tags = Mock()
    monkeypatch.setattr(pipeline.mlflow, "log_params", log_params)
    monkeypatch.setattr(pipeline.mlflow, "set_tags", set_tags)
    monkeypatch.setattr(pipeline.mlflow, "log_metrics", Mock())
    monkeypatch.setattr(pipeline.mlflow, "log_dict", Mock())
    monkeypatch.setattr(pipeline.mlflow, "log_artifact", Mock())

    effective = dict(config.BASELINE_HYPERPARAMETERS)
    metadata = {
        "sample_size": 1000, "train_size": 800, "test_size": 200,
        "execution_type": "technical_validation_sample",
        "dataset_id": "test-dataset",
    }
    pipeline._log_active_run(
        {"accuracy": 0.5, "f1_macro": 0.4,
         "confusion_matrix_labels": [], "confusion_matrix": []},
        metadata, tmp_path / "model", tmp_path / "meta", tmp_path / "results",
        hyperparameters=effective, model_role="baseline", comparison_id="cmp-123",
        split_fingerprint="f" * 64,
    )

    params = log_params.call_args.args[0]
    assert params["n_estimators"] == str(effective["n_estimators"])
    assert params["n_jobs"] == "1"
    assert params["model_role"] == "baseline"
    assert params["comparison_id"] == "cmp-123"
    assert params["data_split_fingerprint"] == "f" * 64
    tags = set_tags.call_args.args[0]
    assert tags["model_role"] == "baseline"
    assert tags["comparison_id"] == "cmp-123"
    assert tags["data_split_fingerprint"] == "f" * 64


def test_registers_independent_versions_without_alias_mutations(monkeypatch):
    class FakeClient:
        def __init__(self):
            self.versions = []
            self.version_tags = []
            self.alias_calls = []

        def search_model_versions(self, _filter):
            return list(self.versions)

        def set_model_version_tag(self, name, version, key, value):
            self.version_tags.append((name, version, key, value))

        def set_registered_model_alias(self, *args):
            self.alias_calls.append(("set", args))

        def delete_registered_model_alias(self, *args):
            self.alias_calls.append(("delete", args))

    client = FakeClient()

    def register_side_effect(model_uri, name):
        run_id = model_uri.split("/")[1]
        version = SimpleNamespace(version=str(len(client.versions) + 1), run_id=run_id)
        client.versions.append(version)
        return version

    monkeypatch.setattr(registry, "_client", lambda: client)
    monkeypatch.setattr(registry.mlflow, "register_model", register_side_effect)

    baseline = registry.register_model_version(
        "runs:/run-baseline/model", "run-baseline", name="sdss17_xgboost",
        tags={"model_role": "baseline", "comparison_id": "cmp-123"},
    )
    challenger = registry.register_model_version(
        "runs:/run-challenger/model", "run-challenger", name="sdss17_xgboost",
        tags={"model_role": "challenger", "comparison_id": "cmp-123"},
    )
    retry = registry.register_model_version(
        "runs:/run-baseline/model", "run-baseline", name="sdss17_xgboost",
        tags={"model_role": "baseline", "comparison_id": "cmp-123"},
    )

    assert baseline["version"] == 1
    assert challenger["version"] == 2
    assert retry["version"] == baseline["version"]
    assert baseline["tags"]["model_role"] == "baseline"
    assert challenger["tags"]["model_role"] == "challenger"
    assert baseline["tags"]["comparison_id"] == challenger["tags"]["comparison_id"]
    assert client.alias_calls == []
