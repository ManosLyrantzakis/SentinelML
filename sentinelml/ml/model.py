"""Loading and running the trained classifier."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from sentinelml.ml.features import FEATURE_COLUMNS

logger = logging.getLogger("sentinelml")

DEFAULT_THRESHOLD = 0.5


class ModelLoadError(RuntimeError):
    """The model file is missing, unreadable, or not the expected pipeline."""


@dataclass(frozen=True)
class ModelMetadata:
    name: str = "random_forest"
    version: str = "unversioned"
    threshold: float = DEFAULT_THRESHOLD
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Prediction:
    prediction: int
    label: str
    attack_probability: float
    threshold: float


def label_for(prediction: int) -> str:
    return "Attack" if prediction == 1 else "Normal"


class IntrusionModel:
    """Wraps the scikit-learn pipeline with a decision threshold."""

    def __init__(self, pipeline: Any, metadata: ModelMetadata | None = None):
        self.pipeline = pipeline
        self.metadata = metadata or ModelMetadata()

    @property
    def threshold(self) -> float:
        return self.metadata.threshold

    def predict_one(self, features: dict[str, Any]) -> Prediction:
        frame = pd.DataFrame([features], columns=FEATURE_COLUMNS)
        probability = float(self.pipeline.predict_proba(frame)[0][1])
        prediction = int(probability >= self.threshold)
        return Prediction(
            prediction=prediction,
            label=label_for(prediction),
            attack_probability=probability,
            threshold=self.threshold,
        )


def load_metadata(path: Path) -> ModelMetadata:
    if not path.exists():
        return ModelMetadata()

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ModelLoadError(f"Cannot read model metadata at {path}: {error}") from error

    threshold = float(raw.get("threshold", DEFAULT_THRESHOLD))
    if not 0.0 < threshold < 1.0:
        raise ModelLoadError(f"Model threshold must be between 0 and 1, got {threshold}")

    known = {"name", "version", "threshold"}
    return ModelMetadata(
        name=str(raw.get("name", "random_forest")),
        version=str(raw.get("version", "unversioned")),
        threshold=threshold,
        extra={key: value for key, value in raw.items() if key not in known},
    )


def load_model(model_path: Path, metadata_path: Path | None = None) -> IntrusionModel:
    if not model_path.exists():
        raise ModelLoadError(f"Model file not found: {model_path}")

    try:
        pipeline = joblib.load(model_path)
    except Exception as error:  # joblib can raise many unpickling errors
        raise ModelLoadError(f"Cannot load model from {model_path}: {error}") from error

    if not hasattr(pipeline, "predict_proba"):
        raise ModelLoadError("Loaded object does not support predict_proba")

    expected = list(getattr(pipeline, "feature_names_in_", []))
    if expected != FEATURE_COLUMNS:
        raise ModelLoadError(
            "Model features do not match the API schema. "
            f"Missing: {sorted(set(FEATURE_COLUMNS) - set(expected))}, "
            f"unexpected: {sorted(set(expected) - set(FEATURE_COLUMNS))}"
        )

    metadata = load_metadata(metadata_path) if metadata_path else ModelMetadata()
    logger.info(
        "Model loaded | name=%s | version=%s | threshold=%.3f",
        metadata.name,
        metadata.version,
        metadata.threshold,
    )
    return IntrusionModel(pipeline, metadata)
