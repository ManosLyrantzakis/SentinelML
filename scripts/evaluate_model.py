"""Evaluate the model the API serves on the UNSW-NB15 test CSV.

Usage (from the project root):
    python -m scripts.evaluate_model [--test PATH]

Uses the same model file and decision threshold as the API (MODEL_PATH and its
sidecar .json) and writes reports/unsw_test_metrics.json, which /metrics and
the dashboard display.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sentinelml.config import BASE_DIR, Settings
from sentinelml.ml.evaluation import classification_metrics
from sentinelml.ml.features import FEATURE_COLUMNS
from sentinelml.ml.model import load_model
from sentinelml.ml.pipeline import load_dataset, split_features_target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--test", type=Path, default=BASE_DIR / "archive" / "UNSW_NB15_testing-set.csv"
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    model = load_model(settings.model_path, settings.model_metadata_path)

    print(f"Loading {args.test.name} ...")
    X_test, y_test = split_features_target(load_dataset(args.test))
    probability = model.pipeline.predict_proba(X_test)[:, 1]

    tuned = classification_metrics(y_test, probability, model.threshold)
    results = {
        "dataset": f"UNSW-NB15 {args.test.name}",
        "model": model.metadata.name,
        "model_version": model.metadata.version,
        "test_samples": tuned["samples"],
        "features": len(FEATURE_COLUMNS),
        **{k: v for k, v in tuned.items() if k != "samples"},
        "default_threshold_metrics": classification_metrics(y_test, probability, 0.5),
    }

    settings.metrics_path.parent.mkdir(exist_ok=True)
    settings.metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    cm = tuned["confusion_matrix"]
    print(f"\nModel {model.metadata.name} {model.metadata.version} · threshold {model.threshold:.3f}")
    print(f"Accuracy          {tuned['accuracy']:.4%}")
    print(f"Attack precision  {tuned['attack_precision']:.4%}")
    print(f"Attack recall     {tuned['attack_recall']:.4%}")
    print(f"Attack F1         {tuned['attack_f1']:.4%}")
    print(f"ROC-AUC           {tuned['roc_auc']:.4f}")
    print(f"PR-AUC            {tuned['pr_auc']:.4f}")
    print("\n                 Predicted Normal | Predicted Attack")
    print(f"Actual Normal    {cm['true_negative']:>16,} | {cm['false_positive']:>16,}")
    print(f"Actual Attack    {cm['false_negative']:>16,} | {cm['true_positive']:>16,}")
    print(f"\nSaved to {settings.metrics_path}")


if __name__ == "__main__":
    main()
