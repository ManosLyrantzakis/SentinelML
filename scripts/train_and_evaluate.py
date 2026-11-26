"""Train Random Forest and XGBoost, tune thresholds, compare, and check leakage.

Usage (from the project root):
    python -m scripts.train_and_evaluate
    python -m scripts.train_and_evaluate --deploy random_forest xgboost

Outputs:
    reports/model_comparison.json   metrics for both models
    reports/leakage_report.json     split and feature leakage checks
    reports/figures/*.png           confusion matrix, ROC, PR, threshold, importance
With --deploy NAME [NAME ...] each chosen model is written to
models/NAME_model.joblib with a sidecar NAME_model.json (threshold + version),
and its test report to reports/metrics/NAME.json. The API serves every model
in models/ and the dashboard lets the user pick one.

The decision threshold is chosen on 5-fold out-of-fold predictions from the
training set. Identical rows share a group so a duplicate never sits in both
the fitting and the validation fold. The test set is only used for the final
numbers.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict

from scripts import plots
from sentinelml.config import BASE_DIR
from sentinelml.ml.evaluation import (
    classification_metrics,
    duplicate_groups,
    leakage_report,
    select_threshold,
    unseen_test_rows_mask,
)
from sentinelml.ml.features import FEATURE_COLUMNS
from sentinelml.ml.pipeline import (
    RANDOM_STATE,
    build_random_forest,
    build_xgboost,
    load_dataset,
    split_features_target,
)

ARCHIVE = BASE_DIR / "archive"
REPORTS = BASE_DIR / "reports"
FIGURES = REPORTS / "figures"
MODELS = BASE_DIR / "models"


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=BASE_DIR, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def make_model(name: str, y_train):
    if name == "random_forest":
        return build_random_forest()
    negatives, positives = int((y_train == 0).sum()), int((y_train == 1).sum())
    return build_xgboost(positive_weight=negatives / positives)


def permutation_ranking(model, X, y, sample_size: int) -> dict:
    rng = np.random.default_rng(RANDOM_STATE)
    index = rng.choice(len(X), size=min(sample_size, len(X)), replace=False)
    result = permutation_importance(
        model, X.iloc[index], y.iloc[index],
        scoring="roc_auc", n_repeats=3, random_state=RANDOM_STATE, n_jobs=1,
    )
    order = np.argsort(-result.importances_mean)
    return {
        X.columns[i]: {
            "mean": float(result.importances_mean[i]),
            "std": float(result.importances_std[i]),
        }
        for i in order
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--train", type=Path, default=ARCHIVE / "UNSW_NB15_training-set.csv")
    parser.add_argument("--test", type=Path, default=ARCHIVE / "UNSW_NB15_testing-set.csv")
    parser.add_argument("--models", nargs="+", default=["random_forest", "xgboost"],
                        choices=["random_forest", "xgboost"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--beta", type=float, default=2.0,
                        help="F-beta used to pick the threshold (2 favours recall)")
    parser.add_argument("--importance-sample", type=int, default=20_000)
    parser.add_argument("--deploy", nargs="+", default=[],
                        choices=["random_forest", "xgboost"])
    args = parser.parse_args()

    print(f"Loading {args.train.name} and {args.test.name} ...")
    train, test = load_dataset(args.train), load_dataset(args.test)
    X_train, y_train = split_features_target(train)
    X_test, y_test = split_features_target(test)

    print("Running leakage checks ...")
    leakage = leakage_report(train, test)
    unseen = unseen_test_rows_mask(train, test)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "leakage_report.json").write_text(json.dumps(leakage, indent=2), "utf-8")

    folds = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=RANDOM_STATE)
    groups = duplicate_groups(train)
    results, curves, importances, fitted = {}, {}, {}, {}

    for name in args.models:
        print(f"\n=== {name} ===")
        started = time.perf_counter()

        print(f"  {args.folds}-fold out-of-fold predictions for threshold selection ...")
        oof = cross_val_predict(
            make_model(name, y_train), X_train, y_train,
            cv=folds, groups=groups, method="predict_proba",
        )[:, 1]
        selection = select_threshold(y_train, oof, beta=args.beta)
        threshold = selection["threshold"]

        print("  fitting on the full training set ...")
        model = make_model(name, y_train).fit(X_train, y_train)
        probability = model.predict_proba(X_test)[:, 1]

        print("  permutation importance ...")
        importances[name] = permutation_ranking(
            model, X_test, y_test, args.importance_sample
        )

        results[name] = {
            "threshold_selection": selection,
            "cross_validation_default": classification_metrics(y_train, oof, 0.5),
            "test_default": classification_metrics(y_test, probability, 0.5),
            "test_tuned": classification_metrics(y_test, probability, threshold),
            "test_tuned_unseen_rows_only": classification_metrics(
                y_test[unseen], probability[unseen], threshold
            ),
            "permutation_importance_top10": dict(list(importances[name].items())[:10]),
            "seconds": round(time.perf_counter() - started, 1),
        }
        curves[name] = (y_test.to_numpy(), probability)
        fitted[name] = model

        d, t = results[name]["test_default"], results[name]["test_tuned"]
        print(f"  threshold 0.500 -> recall {d['attack_recall']:.4f} "
              f"precision {d['attack_precision']:.4f} FN {d['confusion_matrix']['false_negative']:,}")
        print(f"  threshold {threshold:.3f} -> recall {t['attack_recall']:.4f} "
              f"precision {t['attack_precision']:.4f} FN {t['confusion_matrix']['false_negative']:,}")
        print(f"  ROC-AUC {t['roc_auc']:.4f} | PR-AUC {t['pr_auc']:.4f}")

    comparison = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "train_file": args.train.name,
        "test_file": args.test.name,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "test_rows_unseen_in_train": int(unseen.sum()),
        "models": results,
    }
    (REPORTS / "model_comparison.json").write_text(json.dumps(comparison, indent=2), "utf-8")

    print("\nWriting figures ...")
    plots.confusion_matrices(results, FIGURES / "confusion_matrix.png")
    plots.roc_curves(curves, results, FIGURES / "roc_curve.png")
    plots.pr_curves(curves, results, FIGURES / "pr_curve.png")
    plots.threshold_curves(curves, results, FIGURES / "threshold_curve.png")
    plots.feature_importance(importances, FIGURES / "feature_importance.png")

    for name in args.deploy:
        if name not in fitted:
            parser.error(f"--deploy {name} requires {name} in --models")
        deploy(name, fitted[name], results[name], comparison)

    print("Done.")


def deploy(name: str, model, result: dict, comparison: dict) -> None:
    MODELS.mkdir(exist_ok=True)
    model_path = MODELS / f"{name}_model.joblib"
    joblib.dump(model, model_path)

    version = f"{datetime.now(timezone.utc):%Y%m%d}-{comparison['git_commit']}"
    metadata = {
        "name": name,
        "version": version,
        "threshold": result["threshold_selection"]["threshold"],
        "threshold_selection": result["threshold_selection"],
        "features": FEATURE_COLUMNS,
        "trained_on": comparison["train_file"],
        "trained_at": comparison["generated_at"],
        "git_commit": comparison["git_commit"],
    }
    model_path.with_suffix(".json").write_text(json.dumps(metadata, indent=2), "utf-8")

    tuned = result["test_tuned"]
    dashboard_metrics = {
        "dataset": f"UNSW-NB15 {comparison['test_file']}",
        "model": name,
        "model_version": version,
        "test_samples": tuned["samples"],
        "features": len(FEATURE_COLUMNS),
        **{k: v for k, v in tuned.items() if k != "samples"},
        "default_threshold_metrics": result["test_default"],
    }
    metrics_dir = REPORTS / "metrics"
    metrics_dir.mkdir(exist_ok=True)
    (metrics_dir / f"{name}.json").write_text(
        json.dumps(dashboard_metrics, indent=2), "utf-8"
    )
    print(f"Deployed {name} -> {model_path.name} (threshold {metadata['threshold']:.3f})")


if __name__ == "__main__":
    main()
