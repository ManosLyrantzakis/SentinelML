"""All models the API can serve, selectable per request."""

from __future__ import annotations

import logging
from pathlib import Path

from sentinelml.ml.model import IntrusionModel, ModelLoadError, load_model

logger = logging.getLogger("sentinelml")

MODEL_SUFFIX = "_model.joblib"
DISPLAY_NAMES = {"random_forest": "Random Forest", "xgboost": "XGBoost"}


def display_name(name: str) -> str:
    return DISPLAY_NAMES.get(name, name.replace("_", " ").title())


class UnknownModelError(KeyError):
    pass


class ModelRegistry:
    def __init__(self, models: dict[str, IntrusionModel], default: str):
        if default not in models:
            raise ModelLoadError(
                f"Default model '{default}' is not available. Loaded: {sorted(models)}"
            )
        self.models = dict(models)
        self.default = default

    @property
    def names(self) -> list[str]:
        # Default first, then alphabetical: a stable order for the dashboard.
        return [self.default, *sorted(n for n in self.models if n != self.default)]

    def resolve(self, name: str | None) -> tuple[str, IntrusionModel]:
        key = name or self.default
        if key not in self.models:
            raise UnknownModelError(key)
        return key, self.models[key]

    def describe(self) -> list[dict]:
        return [
            {
                "name": name,
                "display_name": display_name(name),
                "version": self.models[name].metadata.version,
                "threshold": self.models[name].threshold,
                "default": name == self.default,
            }
            for name in self.names
        ]


def model_name_from_path(path: Path) -> str:
    return path.name.removesuffix(MODEL_SUFFIX)


def load_registry(models_dir: Path, default: str) -> ModelRegistry:
    """Load every models/<name>_model.joblib.

    The default model must load, otherwise startup fails. Any other model that
    fails (e.g. xgboost not installed) is skipped with an error in the log, so
    one broken optional model cannot take the API down.
    """
    paths = sorted(models_dir.glob(f"*{MODEL_SUFFIX}"))
    if not paths:
        raise ModelLoadError(f"No *{MODEL_SUFFIX} files found in {models_dir}")

    models: dict[str, IntrusionModel] = {}
    for path in paths:
        name = model_name_from_path(path)
        try:
            models[name] = load_model(path, path.with_suffix(".json"))
        except ModelLoadError:
            if name == default:
                raise
            logger.exception("Skipping model '%s': it could not be loaded", name)

    return ModelRegistry(models, default)
