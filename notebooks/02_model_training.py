# %% [markdown]
# # 02 – Model Training & Comparison
# Train Random Forest and XGBoost, compare on validation set.

# %%
import sys; sys.path.insert(0, "..")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from utils.config_loader import load_config, get_class_names
from data_pipeline.dataset_builder import build_tabular_dataset, split_dataset
from models.classical_ml.random_forest_model import RandomForestModel
from models.classical_ml.xgboost_model import XGBoostModel
from evaluation.metrics import compute_metrics, plot_confusion_matrix, plot_per_class_metrics

cfg          = load_config("../config/config.yaml")
class_names  = get_class_names(cfg)
print("Classes:", class_names)

# %%
# --- Build dataset ------------------------------------------------------------
X, y = build_tabular_dataset("../data/processed", "../data/labels", cfg)
X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(X, y, cfg)

print(f"Train: {len(X_train):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")
print(f"Features: {X.shape[1]}")
print(f"\nClass distribution (train):\n{y_train.value_counts().sort_index()}")

# %%
# --- Train Random Forest ------------------------------------------------------
rf_model = RandomForestModel(cfg)
rf_model.train(X_train, y_train, X_val, y_val)
rf_model.save("../outputs/rf_model.pkl")

# %%
# --- Train XGBoost ------------------------------------------------------------
xgb_model = XGBoostModel(cfg)
xgb_model.train(X_train, y_train, X_val, y_val)
xgb_model.save("../outputs/xgb_model.pkl")

# %%
# --- Compare on test set ------------------------------------------------------
results = {}
for name, model in [("RandomForest", rf_model), ("XGBoost", xgb_model)]:
    y_pred   = np.array(model.predict(X_test))
    metrics  = compute_metrics(np.array(y_test), y_pred, class_names)
    results[name] = metrics
    print(f"\n{'='*50}\n{name}\n{'='*50}")
    print(f"OA={metrics['overall_accuracy']:.4f}  κ={metrics['kappa']:.4f}  "
          f"macro-F1={metrics['macro_f1']:.4f}  macro-IoU={metrics['macro_iou']:.4f}")

# %%
# --- Confusion matrices -------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(20, 8))
for ax, (name, metrics) in zip(axes, results.items()):
    import seaborn as sns
    cm_norm = metrics["confusion_matrix"].astype(float)
    cm_norm /= (cm_norm.sum(axis=1, keepdims=True) + 1e-9)
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, linewidths=0.5, vmin=0, vmax=1)
    ax.set_title(f"{name} Confusion Matrix", fontsize=13)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")

plt.tight_layout()
plt.savefig("../outputs/reports/model_comparison_cm.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# --- Summary bar chart --------------------------------------------------------
summary = pd.DataFrame({
    name: {
        "Overall Accuracy": m["overall_accuracy"],
        "Kappa":            m["kappa"],
        "Macro F1":         m["macro_f1"],
        "Macro IoU":        m["macro_iou"],
    }
    for name, m in results.items()
}).T

summary.plot(kind="bar", figsize=(10, 5), rot=0, ylim=(0, 1.05), colormap="Set2", edgecolor="k")
plt.title("Model Comparison — Test Set")
plt.ylabel("Score")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("../outputs/reports/model_comparison_summary.png", dpi=150, bbox_inches="tight")
plt.show()
print(summary.round(4))
