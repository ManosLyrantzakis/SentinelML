"""Evaluate the models the API serves on the UNSW-NB15 test CSV.

Usage (from the project root):
    python -m scripts.evaluate_model                 # every model in models/
    python -m scripts.evaluate_model --model xgboost

Uses the same model files and decision thresholds as the API and writes
reports/metrics/<name>.json, which /metrics and the dashboard display.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sentinelml.config import BASE_DIR, Settings
from sentinelml.ml.evaluation import classification_metrics
from sentinelml.ml.features import FEATURE_COLUMNS
from sentinelml.ml.pipeline import load_dataset, split_features_target
from sentinelml.ml.registry import load_registry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--test", type=Path, default=BASE_DIR / "archive" / "UNSW_NB15_testing-set.csv"
    )
    parser.add_argument("--model", help="evaluate only this model")
    args = parser.parse_args()

    settings = Settings.from_env()
    registry = load_registry(settings.models_dir, settings.default_model)
    names = [args.model] if args.model else registry.names

    print(f"Loading {args.test.name} ...")
    X_test, y_test = split_features_target(load_dataset(args.test))
    settings.metrics_dir.mkdir(parents=True, exist_ok=True)

    for name in names:
        _, model = registry.resolve(name)
        probability = model.pipeline.predict_proba(X_test)[:, 1]
        tuned = classification_metrics(y_test, probability, model.threshold)
        results = {
            "dataset": f"UNSW-NB15 {args.test.name}",
            "model": name,
            "model_version": model.metadata.version,
            "test_samples": tuned["samples"],
            "features": len(FEATURE_COLUMNS),
            **{k: v for k, v in tuned.items() if k != "samples"},
            "default_threshold_metrics": classification_metrics(y_test, probability, 0.5),
        }
        path = settings.metrics_dir / f"{name}.json"
        path.write_text(json.dumps(results, indent=2), encoding="utf-8")

        cm = tuned["confusion_matrix"]
        print(f"\n{name} {model.metadata.version} · threshold {model.threshold:.3f}")
        print(f"  Accuracy {tuned['accuracy']:.4%} | Precision {tuned['attack_precision']:.4%} "
              f"| Recall {tuned['attack_recall']:.4%} | F1 {tuned['attack_f1']:.4%}")
        print(f"  ROC-AUC {tuned['roc_auc']:.4f} | PR-AUC {tuned['pr_auc']:.4f}")
        print(f"  TN {cm['true_negative']:,} FP {cm['false_positive']:,} "
              f"FN {cm['false_negative']:,} TP {cm['true_positive']:,}")
        print(f"  Saved to {path}")


if __name__ == "__main__":
    main()
