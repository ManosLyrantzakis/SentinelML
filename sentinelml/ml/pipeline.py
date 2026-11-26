"""Dataset loading and model pipelines.

Every preprocessing step lives inside the scikit-learn Pipeline, so it is
fitted on training folds only and replayed unchanged at inference time.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from sentinelml.ml.features import (
    CATEGORICAL_FEATURES,
    DROP_COLUMNS,
    FEATURE_COLUMNS,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
)

RANDOM_STATE = 42


def load_dataset(path: Path) -> pd.DataFrame:
    # The Kaggle CSVs start with a UTF-8 BOM; utf-8-sig keeps "id" clean.
    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing = [column for column in [*FEATURE_COLUMNS, TARGET_COLUMN] if column not in frame]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")
    return frame


def split_features_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    features = frame.drop(columns=[c for c in DROP_COLUMNS if c in frame.columns])
    return features[FEATURE_COLUMNS], frame[TARGET_COLUMN].astype(int)


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("numerical", "passthrough", NUMERICAL_FEATURES),
        ]
    )


def build_random_forest(n_jobs: int = -1) -> Pipeline:
    """Same configuration as the model trained in machine_learning.ipynb."""
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=n_jobs,
            class_weight="balanced",
        )),
    ])


def build_xgboost(positive_weight: float = 1.0, n_jobs: int = -1) -> Pipeline:
    from xgboost import XGBClassifier  # optional dependency (requirements-ml.txt)

    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=positive_weight,
            tree_method="hist",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=n_jobs,
        )),
    ])


MODEL_BUILDERS = {
    "random_forest": build_random_forest,
    "xgboost": build_xgboost,
}
