import numpy as np
import pandas as pd
import pytest

from sentinelml.ml.evaluation import (
    classification_metrics,
    duplicate_groups,
    leakage_report,
    select_threshold,
    unseen_test_rows_mask,
)
from sentinelml.ml.features import FEATURE_COLUMNS
from sentinelml.ml.pipeline import build_random_forest, split_features_target
from tests.conftest import SAMPLE_TRAFFIC


def synthetic_frame(rows: int, seed: int) -> pd.DataFrame:
    """Small UNSW-shaped dataset where sttl separates the classes."""
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 2, rows)
    frame = pd.DataFrame([SAMPLE_TRAFFIC] * rows)
    frame["sbytes"] = rng.integers(100, 5000, rows)
    frame["sttl"] = np.where(label == 1, 254, 31) + rng.integers(0, 2, rows)
    frame["proto"] = rng.choice(["tcp", "udp"], rows)
    frame["id"] = np.arange(rows)
    frame["attack_cat"] = np.where(label == 1, "Exploits", "Normal")
    frame["label"] = label
    return frame


def test_split_drops_id_and_target_columns():
    X, y = split_features_target(synthetic_frame(20, 0))
    assert list(X.columns) == FEATURE_COLUMNS
    assert {"id", "label", "attack_cat"}.isdisjoint(X.columns)
    assert len(y) == 20


def test_random_forest_pipeline_trains_and_predicts():
    X, y = split_features_target(synthetic_frame(200, 1))
    model = build_random_forest(n_jobs=1).fit(X, y)
    probability = model.predict_proba(X)[:, 1]
    assert ((probability >= 0) & (probability <= 1)).all()
    assert classification_metrics(y, probability)["accuracy"] > 0.95


def test_pipeline_ignores_unseen_categories():
    X, y = split_features_target(synthetic_frame(100, 2))
    model = build_random_forest(n_jobs=1).fit(X, y)
    X_new = X.head(1).copy()
    X_new["proto"] = "sctp"
    assert model.predict_proba(X_new).shape == (1, 2)


def test_classification_metrics_confusion_matrix():
    y = [0, 0, 1, 1]
    p = [0.1, 0.6, 0.4, 0.9]
    m = classification_metrics(y, p, threshold=0.5)
    assert m["confusion_matrix"] == {
        "true_negative": 1, "false_positive": 1,
        "false_negative": 1, "true_positive": 1,
    }
    assert m["attack_recall"] == 0.5
    assert m["false_negative_rate"] == 0.5
    assert m["roc_auc"] == 0.75


def test_lower_threshold_raises_recall():
    y = [0, 0, 1, 1]
    p = [0.1, 0.6, 0.4, 0.9]
    assert classification_metrics(y, p, 0.3)["attack_recall"] == 1.0


def test_select_threshold_prefers_recall():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 2000)
    p = np.clip(y * 0.35 + rng.random(2000) * 0.65, 0, 1)

    f2 = select_threshold(y, p, beta=2)
    f1 = select_threshold(y, p, beta=1)

    assert 0 < f2["threshold"] < 1
    assert f2["threshold"] <= f1["threshold"]
    assert f2["oof_recall"] >= f1["oof_recall"]


def test_leakage_report_finds_overlap_and_swapped_labels():
    train = synthetic_frame(50, 4)
    test = synthetic_frame(30, 5)
    test.iloc[:5] = train.iloc[:5].to_numpy()          # 5 exact duplicates
    test.loc[0, "label"] = 1 - train.loc[0, "label"]    # one with a different label

    report = leakage_report(train, test)

    assert report["test_rows_also_in_train"] == 5
    assert report["test_rows_in_train_with_different_label"] == 1
    assert report["id_column_excluded_from_features"] is True
    assert "sttl" in report["suspicious_features_auc_ge_0_95"]
    assert unseen_test_rows_mask(train, test).sum() == 25


def test_leakage_report_does_not_flag_non_official_sizes():
    train = synthetic_frame(10, 6)
    test = synthetic_frame(10, 7)
    report = leakage_report(train, test)
    assert report["split_swapped_vs_official"] is False


@pytest.mark.parametrize("column", ["id", "attack_cat", "label"])
def test_target_related_columns_never_reach_the_model(column):
    assert column not in FEATURE_COLUMNS


def test_duplicate_groups_share_an_id():
    frame = synthetic_frame(6, 8)
    frame.iloc[3] = frame.iloc[0].to_numpy()
    groups = duplicate_groups(frame)
    assert groups[0] == groups[3]
    assert len(set(groups)) == 5
