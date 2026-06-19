"""
evaluation/metrics.py

Comprehensive evaluation: classification report, confusion matrix,
per-class IoU, kappa coefficient, and geospatial accuracy assessment.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    jaccard_score,
)

from utils.logger import get_logger

log = get_logger("metrics")


# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict:
    """
    Compute and return a comprehensive metrics dictionary.

    Returns
    -------
    dict with keys:
        overall_accuracy, kappa, per_class (DataFrame),
        confusion_matrix, macro_f1, weighted_f1,
        macro_iou, weighted_iou
    """
    oa    = np.mean(y_true == y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    cm    = confusion_matrix(y_true, y_pred)

    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    per_class_rows = []
    for cls in class_names:
        iou = jaccard_score(y_true, y_pred,
                            labels=[class_names.index(cls)],
                            average=None, zero_division=0)
        per_class_rows.append({
            "class":     cls,
            "precision": report[cls]["precision"],
            "recall":    report[cls]["recall"],
            "f1_score":  report[cls]["f1-score"],
            "support":   int(report[cls]["support"]),
            "iou":       float(iou[0]) if len(iou) else 0.0,
        })

    per_class_df = pd.DataFrame(per_class_rows)

    macro_iou    = per_class_df["iou"].mean()
    weighted_iou = np.average(
        per_class_df["iou"],
        weights=per_class_df["support"] / per_class_df["support"].sum(),
    )

    results = {
        "overall_accuracy": oa,
        "kappa":            kappa,
        "macro_f1":         report["macro avg"]["f1-score"],
        "weighted_f1":      report["weighted avg"]["f1-score"],
        "macro_iou":        macro_iou,
        "weighted_iou":     weighted_iou,
        "per_class":        per_class_df,
        "confusion_matrix": cm,
    }

    log.info(
        f"OA={oa:.4f} | κ={kappa:.4f} | macro-F1={results['macro_f1']:.4f} | "
        f"macro-IoU={macro_iou:.4f}"
    )
    return results


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    output_path: str | Path | None = None,
    normalise: bool = True,
) -> plt.Figure:
    """Plot and optionally save a normalised confusion matrix heatmap."""
    if normalise:
        cm_plot = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
        fmt, vmax = ".2f", 1.0
    else:
        cm_plot = cm
        fmt, vmax = "d", None

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm_plot,
        annot=True, fmt=fmt, cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        vmin=0, vmax=vmax, ax=ax, linewidths=0.5,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True",      fontsize=12)
    ax.set_title("Confusion Matrix" + (" (Normalised)" if normalise else ""), fontsize=14)
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        log.info(f"Confusion matrix saved → {output_path}")

    return fig


def plot_per_class_metrics(
    per_class_df: pd.DataFrame,
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Grouped bar chart of precision, recall, F1, and IoU per class."""
    metrics_cols = ["precision", "recall", "f1_score", "iou"]
    x = np.arange(len(per_class_df))
    width = 0.2

    fig, ax = plt.subplots(figsize=(14, 6))
    colours = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    for i, (col, colour) in enumerate(zip(metrics_cols, colours)):
        ax.bar(x + i * width, per_class_df[col], width, label=col.replace("_", " ").title(),
               color=colour, alpha=0.85)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(per_class_df["class"], rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Per-Class Classification Metrics")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        log.info(f"Per-class metrics chart saved → {output_path}")

    return fig


# ---------------------------------------------------------------------------
# CSV report
# ---------------------------------------------------------------------------

def save_evaluation_report(
    metrics: dict,
    output_dir: str | Path,
    model_name: str = "model",
) -> None:
    """
    Save CSV files:
      - per_class_metrics.csv
      - overall_metrics.csv
      - confusion_matrix.csv
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics["per_class"].to_csv(
        output_dir / f"{model_name}_per_class_metrics.csv", index=False
    )

    overall = {
        "model":             model_name,
        "overall_accuracy":  metrics["overall_accuracy"],
        "kappa":             metrics["kappa"],
        "macro_f1":          metrics["macro_f1"],
        "weighted_f1":       metrics["weighted_f1"],
        "macro_iou":         metrics["macro_iou"],
        "weighted_iou":      metrics["weighted_iou"],
    }
    pd.DataFrame([overall]).to_csv(
        output_dir / f"{model_name}_overall_metrics.csv", index=False
    )

    cm_df = pd.DataFrame(
        metrics["confusion_matrix"],
        index=metrics["per_class"]["class"],
        columns=metrics["per_class"]["class"],
    )
    cm_df.to_csv(output_dir / f"{model_name}_confusion_matrix.csv")

    log.info(f"Evaluation reports saved → {output_dir}")
