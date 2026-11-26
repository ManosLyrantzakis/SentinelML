"""Metrics, threshold selection, and data-leakage checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from sentinelml.ml.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERICAL_FEATURES

# Published UNSW-NB15 partition sizes (Moustafa & Slay, 2015).
OFFICIAL_TRAIN_ROWS = 175_341
OFFICIAL_TEST_ROWS = 82_332


def classification_metrics(y_true, attack_probability, threshold: float = 0.5) -> dict:
    """Threshold metrics plus ranking metrics, with attack (1) as positive class."""
    y_true = np.asarray(y_true).astype(int)
    probability = np.asarray(attack_probability, dtype=float)
    y_pred = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": float(threshold),
        "samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "attack_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "attack_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "attack_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "attack_f2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "normal_recall": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else 0.0,
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "pr_auc": float(average_precision_score(y_true, probability)),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }


def select_threshold(y_true, attack_probability, beta: float = 2.0) -> dict:
    """Pick the threshold that maximises F-beta.

    beta=2 weights recall twice as much as precision, because a missed attack
    (false negative) costs more than a false alarm in intrusion detection.
    Call this on out-of-fold training predictions, never on the test set.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, attack_probability)
    # precision/recall have one more element than thresholds; drop the last point.
    precision, recall = precision[:-1], recall[:-1]
    denominator = beta**2 * precision + recall
    scores = np.divide(
        (1 + beta**2) * precision * recall,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    best = int(np.argmax(scores))
    return {
        "method": f"max F{beta:g} on out-of-fold training predictions",
        "beta": beta,
        "threshold": float(thresholds[best]),
        "oof_precision": float(precision[best]),
        "oof_recall": float(recall[best]),
        "oof_f_beta": float(scores[best]),
    }


def _row_keys(frame: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(frame[FEATURE_COLUMNS], index=False)


def duplicate_groups(frame: pd.DataFrame) -> np.ndarray:
    """Group id per distinct feature vector, for grouped cross-validation."""
    return pd.factorize(_row_keys(frame))[0]


def leakage_report(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Checks that the train/test split and features are safe to evaluate on."""
    train_keys = _row_keys(train)
    test_keys = _row_keys(test)
    in_train = test_keys.isin(set(train_keys))

    # Same features but a different label in train and test.
    joined = pd.DataFrame({"key": train_keys, "label": train["label"].to_numpy()})
    train_labels = joined.groupby("key")["label"].agg(lambda s: set(s))
    conflicting = sum(
        1
        for key, label in zip(test_keys[in_train], test.loc[in_train.to_numpy(), "label"])
        if label not in train_labels[key]
    )

    single_feature_auc = {}
    for column in NUMERICAL_FEATURES:
        auc = roc_auc_score(train["label"], train[column])
        single_feature_auc[column] = float(max(auc, 1 - auc))
    id_auc = None
    if "id" in train.columns:
        auc = roc_auc_score(train["label"], train["id"])
        id_auc = float(max(auc, 1 - auc))

    unseen_categories = {
        column: sorted(set(test[column]) - set(train[column]))
        for column in CATEGORICAL_FEATURES
    }

    suspicious = {k: v for k, v in single_feature_auc.items() if v >= 0.95}
    split_swapped = len(train) == OFFICIAL_TEST_ROWS and len(test) == OFFICIAL_TRAIN_ROWS

    return {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "split_matches_official_sizes": len(train) == OFFICIAL_TRAIN_ROWS
        and len(test) == OFFICIAL_TEST_ROWS,
        "split_swapped_vs_official": bool(split_swapped),
        "duplicate_rows_within_train": int(train_keys.duplicated().sum()),
        "duplicate_rows_within_test": int(test_keys.duplicated().sum()),
        "test_rows_also_in_train": int(in_train.sum()),
        "test_rows_also_in_train_fraction": float(in_train.mean()),
        "test_rows_in_train_with_different_label": int(conflicting),
        "id_column_auc": id_auc,
        "id_column_excluded_from_features": "id" not in FEATURE_COLUMNS,
        "attack_cat_excluded_from_features": "attack_cat" not in FEATURE_COLUMNS,
        "preprocessing_inside_pipeline": True,
        "single_feature_auc": dict(
            sorted(single_feature_auc.items(), key=lambda item: -item[1])
        ),
        "suspicious_features_auc_ge_0_95": suspicious,
        "test_categories_unseen_in_train": unseen_categories,
    }


def unseen_test_rows_mask(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Boolean mask of test rows whose feature vector never appears in train."""
    return ~_row_keys(test).isin(set(_row_keys(train))).to_numpy()
