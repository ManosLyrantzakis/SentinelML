"""Static report figures (PNG) for the model evaluation."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

# Fixed categorical order: the colour follows the model, never its rank.
MODEL_COLORS = {"random_forest": "#257de0", "xgboost": "#f47230"}
MODEL_NAMES = {"random_forest": "Random Forest", "xgboost": "XGBoost"}
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
SEQUENTIAL_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#eef5fe", "#9dc8f7", "#338ced", "#1757ac", "#0e3d7e"]
)

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_MUTED,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_MUTED,
    "ytick.color": TEXT_MUTED,
    "font.size": 10,
    "legend.frameon": False,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def confusion_matrices(results: dict, path: Path) -> Path:
    """One panel per model, at that model's tuned threshold."""
    fig, axes = plt.subplots(1, len(results), figsize=(5.2 * len(results), 4.4))
    axes = np.atleast_1d(axes)

    for ax, (name, result) in zip(axes, results.items()):
        cm = result["test_tuned"]["confusion_matrix"]
        matrix = np.array([
            [cm["true_negative"], cm["false_positive"]],
            [cm["false_negative"], cm["true_positive"]],
        ])
        row_share = matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(row_share, cmap=SEQUENTIAL_BLUE, vmin=0, vmax=1)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)

        for i in range(2):
            for j in range(2):
                dark = row_share[i, j] > 0.55
                ax.text(
                    j, i,
                    f"{matrix[i, j]:,}\n{row_share[i, j]:.1%} of row",
                    ha="center", va="center", fontsize=10,
                    color="#ffffff" if dark else TEXT,
                )

        ax.set_xticks([0, 1], ["Normal", "Attack"])
        ax.set_yticks([0, 1], ["Normal", "Attack"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(
            f"{MODEL_NAMES[name]} · threshold {result['test_tuned']['threshold']:.3f}"
        )

    fig.suptitle("Confusion matrix on the test set", x=0.01, ha="left",
                 color=TEXT, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def roc_curves(curves: dict, results: dict, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], color=TEXT_MUTED, linewidth=1, linestyle="--",
            label="Random guess")
    for name, (y_true, probability) in curves.items():
        fpr, tpr, _ = roc_curve(y_true, probability)
        auc = results[name]["test_tuned"]["roc_auc"]
        ax.plot(fpr, tpr, color=MODEL_COLORS[name], linewidth=2,
                label=f"{MODEL_NAMES[name]} (AUC {auc:.4f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate (normal traffic flagged)")
    ax.set_ylabel("True positive rate (attacks caught)")
    ax.set_title("ROC curve · test set")
    ax.legend(loc="lower right")
    return _save(fig, path)


def pr_curves(curves: dict, results: dict, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y_true, probability) in curves.items():
        precision, recall, _ = precision_recall_curve(y_true, probability)
        tuned = results[name]["test_tuned"]
        ax.plot(recall, precision, color=MODEL_COLORS[name], linewidth=2,
                label=f"{MODEL_NAMES[name]} (PR-AUC {tuned['pr_auc']:.4f})")
        ax.plot(tuned["attack_recall"], tuned["attack_precision"], "o",
                markersize=8, color=MODEL_COLORS[name],
                markeredgecolor=SURFACE, markeredgewidth=2)
    base_rate = float(np.mean(next(iter(curves.values()))[0]))
    ax.axhline(base_rate, color=TEXT_MUTED, linewidth=1, linestyle="--",
               label=f"Attack base rate ({base_rate:.1%})")
    ax.set_xlim(0, 1)
    ax.set_ylim(max(0.0, base_rate - 0.1), 1.005)
    ax.set_xlabel("Recall (attacks caught)")
    ax.set_ylabel("Precision (alerts that are real attacks)")
    ax.set_title("Precision-recall curve · test set (dot = tuned threshold)")
    ax.legend(loc="lower left")
    return _save(fig, path)


def threshold_curves(curves: dict, results: dict, path: Path) -> Path:
    """Recall and precision against threshold, one panel per model."""
    fig, axes = plt.subplots(1, len(curves), figsize=(5.6 * len(curves), 4.2),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (name, (y_true, probability)) in zip(axes, curves.items()):
        precision, recall, thresholds = precision_recall_curve(y_true, probability)
        color = MODEL_COLORS[name]
        ax.plot(thresholds, recall[:-1], color=color, linewidth=2, label="Recall")
        ax.plot(thresholds, precision[:-1], color=color, linewidth=2,
                linestyle=(0, (4, 2)), label="Precision")
        tuned = results[name]["threshold_selection"]["threshold"]
        ax.axvline(0.5, color=TEXT_MUTED, linewidth=1, linestyle=":")
        ax.axvline(tuned, color=TEXT, linewidth=1)
        ax.text(tuned, 0.62, f" tuned {tuned:.3f}", color=TEXT, fontsize=9)
        ax.text(0.5, 0.55, " default 0.5", color=TEXT_MUTED, fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        ax.set_xlabel("Attack probability threshold")
        ax.set_title(MODEL_NAMES[name])
        ax.legend(loc="lower right")
    axes[0].set_ylabel("Score on test set")
    fig.tight_layout()
    return _save(fig, path)


def feature_importance(importances: dict, path: Path, top: int = 15) -> Path:
    """Permutation importance (drop in ROC-AUC), one panel per model."""
    fig, axes = plt.subplots(1, len(importances), figsize=(5.6 * len(importances), 6))
    axes = np.atleast_1d(axes)
    for ax, (name, values) in zip(axes, importances.items()):
        items = list(values.items())[:top][::-1]
        labels = [k for k, _ in items]
        means = [v["mean"] for _, v in items]
        stds = [v["std"] for _, v in items]
        ax.barh(labels, means, xerr=stds, color=MODEL_COLORS[name], height=0.6,
                error_kw={"ecolor": TEXT_MUTED, "elinewidth": 1})
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Mean drop in ROC-AUC when shuffled")
        ax.set_title(f"{MODEL_NAMES[name]} · top {top} features")
        ax.tick_params(axis="y", colors=TEXT)
    fig.tight_layout()
    return _save(fig, path)
