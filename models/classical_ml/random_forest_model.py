"""
models/classical_ml/random_forest_model.py

Random Forest land-cover classifier with MLflow tracking,
feature importance reporting, and persistence helpers.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

from utils.logger import get_logger

log = get_logger("random_forest")


class RandomForestModel:
    """
    Wrapper around sklearn RandomForestClassifier with:
      - config-driven hyperparameters
      - MLflow experiment tracking
      - save / load helpers
    """

    def __init__(self, cfg: dict):
        self.cfg    = cfg
        self.rf_cfg = cfg["random_forest"]
        self.class_names = [cfg["land_cover_classes"][k]
                            for k in sorted(cfg["land_cover_classes"])]
        self.model: RandomForestClassifier | None = None

    # ------------------------------------------------------------------
    def build(self) -> None:
        """Instantiate the RandomForestClassifier from config."""
        self.model = RandomForestClassifier(
            n_estimators    = self.rf_cfg["n_estimators"],
            max_depth       = self.rf_cfg["max_depth"],
            min_samples_split = self.rf_cfg["min_samples_split"],
            min_samples_leaf  = self.rf_cfg["min_samples_leaf"],
            n_jobs          = self.rf_cfg["n_jobs"],
            class_weight    = self.rf_cfg["class_weight"],
            random_state    = self.cfg["project"]["seed"],
            verbose         = 1,
        )
        log.info("RandomForestClassifier built")

    # ------------------------------------------------------------------
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> None:
        """Fit the model and log params + metrics to MLflow."""
        if self.model is None:
            self.build()

        mlflow.set_tracking_uri(self.cfg["mlflow"]["tracking_uri"])
        mlflow.set_experiment(self.cfg["mlflow"]["experiment_name"])

        with mlflow.start_run(run_name="RandomForest"):
            mlflow.log_params(self.rf_cfg)

            log.info("Fitting Random Forest …")
            self.model.fit(X_train, y_train)

            # Validation metrics
            y_pred = self.model.predict(X_val)
            report = classification_report(
                y_val, y_pred, target_names=self.class_names, output_dict=True
            )

            mlflow.log_metric("val_accuracy",       report["accuracy"])
            mlflow.log_metric("val_macro_f1",       report["macro avg"]["f1-score"])
            mlflow.log_metric("val_weighted_f1",    report["weighted avg"]["f1-score"])
            for cls in self.class_names:
                safe = cls.replace(" ", "_")
                mlflow.log_metric(f"val_f1_{safe}",        report[cls]["f1-score"])
                mlflow.log_metric(f"val_precision_{safe}", report[cls]["precision"])
                mlflow.log_metric(f"val_recall_{safe}",    report[cls]["recall"])

            # mlflow.sklearn.log_model(self.model, "random_forest_model")

            log.info(
                f"RF training done | accuracy={report['accuracy']:.4f} | "
                f"macro-F1={report['macro avg']['f1-score']:.4f}"
            )

        self._log_feature_importance(X_train.columns.tolist())

    # ------------------------------------------------------------------
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return class-ID predictions."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call train() first.")
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return class probability matrix (N, n_classes)."""
        return self.model.predict_proba(X)

    # ------------------------------------------------------------------
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        """Print and return full classification report on the test set."""
        y_pred = self.predict(X_test)
        report_str = classification_report(
            y_test, y_pred, target_names=self.class_names
        )
        report_dict = classification_report(
            y_test, y_pred, target_names=self.class_names, output_dict=True
        )
        cm = confusion_matrix(y_test, y_pred)

        log.info(f"\n{report_str}")
        return {"report": report_dict, "confusion_matrix": cm}

    # ------------------------------------------------------------------
    def _log_feature_importance(self, feature_names: list[str]) -> None:
        importances = self.model.feature_importances_
        imp_df = pd.DataFrame(
            {"feature": feature_names, "importance": importances}
        ).sort_values("importance", ascending=False)
        log.info(f"Top-10 feature importances:\n{imp_df.head(10).to_string(index=False)}")

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.model, f)
        log.info(f"RF model saved → {path}")

    @classmethod
    def load(cls, path: str | Path, cfg: dict) -> "RandomForestModel":
        obj = cls(cfg)
        with open(path, "rb") as f:
            obj.model = pickle.load(f)
        log.info(f"RF model loaded ← {path}")
        return obj
