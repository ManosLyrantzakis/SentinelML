import json

import joblib
import pytest
from fastapi.testclient import TestClient

from sentinelml.config import Settings
from sentinelml.main import create_app
from sentinelml.ml.features import FEATURE_COLUMNS
from sentinelml.ml.model import IntrusionModel, ModelLoadError, ModelMetadata, load_model
from sentinelml.ml.registry import ModelRegistry, load_registry


class FixedProbability:
    """Stands in for a fitted pipeline with a fixed attack probability."""

    feature_names_in_ = FEATURE_COLUMNS

    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, frame):
        return [[1 - self.probability, self.probability]] * len(frame)


def test_saved_model_loads_and_matches_schema(real_model):
    assert list(real_model.pipeline.feature_names_in_) == FEATURE_COLUMNS


def test_missing_model_file_raises(tmp_path):
    with pytest.raises(ModelLoadError, match="not found"):
        load_model(tmp_path / "missing.joblib")


def test_corrupt_model_file_raises(tmp_path):
    path = tmp_path / "corrupt.joblib"
    path.write_bytes(b"this is not a pickle")
    with pytest.raises(ModelLoadError, match="Cannot load"):
        load_model(path)


class WrongFeatures(FixedProbability):
    feature_names_in_ = ["a", "b"]


def test_model_with_wrong_features_raises(tmp_path):
    path = tmp_path / "wrong.joblib"
    joblib.dump(WrongFeatures(0.5), path)
    with pytest.raises(ModelLoadError, match="do not match"):
        load_model(path)


def test_model_without_predict_proba_raises(tmp_path):
    path = tmp_path / "noproba.joblib"
    joblib.dump({"not": "a model"}, path)
    with pytest.raises(ModelLoadError, match="predict_proba"):
        load_model(path)


def test_metadata_sidecar_sets_threshold(tmp_path):
    model_path = tmp_path / "m.joblib"
    joblib.dump(FixedProbability(0.4), model_path)
    model_path.with_suffix(".json").write_text(
        json.dumps({"name": "test", "version": "1", "threshold": 0.3})
    )

    model = load_model(model_path, model_path.with_suffix(".json"))

    assert model.threshold == 0.3
    assert model.metadata.version == "1"


@pytest.mark.parametrize("threshold", [0, 1, 1.5, -0.1])
def test_metadata_rejects_invalid_threshold(tmp_path, threshold):
    model_path = tmp_path / "m.joblib"
    joblib.dump(FixedProbability(0.4), model_path)
    meta = model_path.with_suffix(".json")
    meta.write_text(json.dumps({"threshold": threshold}))
    with pytest.raises(ModelLoadError, match="threshold"):
        load_model(model_path, meta)


@pytest.mark.parametrize(
    "probability, threshold, expected",
    [(0.4, 0.5, 0), (0.5, 0.5, 1), (0.4, 0.3, 1), (0.29, 0.3, 0)],
)
def test_threshold_decides_label(traffic, probability, threshold, expected):
    model = IntrusionModel(FixedProbability(probability), ModelMetadata(threshold=threshold))
    result = model.predict_one(traffic)
    assert result.prediction == expected
    assert result.label == ("Attack" if expected else "Normal")


def test_app_startup_fails_cleanly_when_model_missing(tmp_path, caplog):
    settings = Settings(models_dir=tmp_path, sqlite_path=tmp_path / "h.db")
    with pytest.raises(ModelLoadError):
        with TestClient(create_app(settings)):
            pass
    assert "Startup aborted: model could not be loaded" in caplog.text


# ---------- registry ----------

def write_model(directory, name, probability=0.4, threshold=None):
    path = directory / f"{name}_model.joblib"
    joblib.dump(FixedProbability(probability), path)
    if threshold is not None:
        path.with_suffix(".json").write_text(json.dumps({"threshold": threshold}))
    return path


def test_registry_loads_every_model_in_directory(tmp_path):
    write_model(tmp_path, "random_forest", threshold=0.3)
    write_model(tmp_path, "xgboost", threshold=0.2)

    registry = load_registry(tmp_path, "random_forest")

    assert registry.names == ["random_forest", "xgboost"]
    assert registry.resolve("xgboost")[1].threshold == 0.2
    assert registry.resolve(None)[0] == "random_forest"


def test_registry_skips_broken_optional_model(tmp_path, caplog):
    write_model(tmp_path, "random_forest")
    (tmp_path / "xgboost_model.joblib").write_bytes(b"broken")

    registry = load_registry(tmp_path, "random_forest")

    assert registry.names == ["random_forest"]
    assert "Skipping model 'xgboost'" in caplog.text


def test_registry_fails_when_default_is_broken(tmp_path):
    (tmp_path / "random_forest_model.joblib").write_bytes(b"broken")
    write_model(tmp_path, "xgboost")
    with pytest.raises(ModelLoadError):
        load_registry(tmp_path, "random_forest")


def test_registry_fails_when_default_is_missing(tmp_path):
    write_model(tmp_path, "xgboost")
    with pytest.raises(ModelLoadError, match="Default model"):
        load_registry(tmp_path, "random_forest")


def test_registry_rejects_unknown_name():
    registry = ModelRegistry({"a": IntrusionModel(FixedProbability(0.1))}, "a")
    with pytest.raises(KeyError):
        registry.resolve("b")
