"""
models/classical_ml/xgboost_model.py

XGBoost land-cover classifier with early stopping, MLflow tracking,
SHAP-based feature importance, and GPU support.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

from utils.logger import get_logger

log = get_logger("xgboost_model")


class XGBoostModel:
    """
    Wrapper around xgboost.XGBClassifier with MLflow tracking
    and config-driven hyperparameters.
    """

    def __init__(self, cfg: dict):
        self.cfg    = cfg
        self.xgb_cfg = cfg["xgboost"]
        self.class_names = [cfg["land_cover_classes"][k]
                            for k in sorted(cfg["land_cover_classes"])]
        self.model: xgb.XGBClassifier | None = None
        self.le = LabelEncoder()

    # ------------------------------------------------------------------
    def build(self) -> None:
        self.model = xgb.XGBClassifier(
            n_estimators      = self.xgb_cfg["n_estimators"],
            max_depth         = self.xgb_cfg["max_depth"],
            learning_rate     = self.xgb_cfg["learning_rate"],
            subsample         = self.xgb_cfg["subsample"],
            colsample_bytree  = self.xgb_cfg["colsample_bytree"],
            eval_metric       = self.xgb_cfg["eval_metric"],
            tree_method       = self.xgb_cfg.get("tree_method", "hist"),
            n_jobs            = self.xgb_cfg["n_jobs"],
            random_state      = self.cfg["project"]["seed"],
            verbosity         = 1,
        )
        log.info("XGBClassifier built")

    # ------------------------------------------------------------------
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        early_stopping_rounds: int = 20,
    ) -> None:
        if self.model is None:
            self.build()

        # XGBoost needs 0-indexed labels
        y_train_enc = self.le.fit_transform(y_train)
        y_val_enc   = self.le.transform(y_val)

        mlflow.set_tracking_uri(self.cfg["mlflow"]["tracking_uri"])
        mlflow.set_experiment(self.cfg["mlflow"]["experiment_name"])

        with mlflow.start_run(run_name="XGBoost"):
            mlflow.log_params(self.xgb_cfg)

            log.info("Fitting XGBoost …")
            self.model.fit(
                X_train, y_train_enc,
                eval_set=[(X_val, y_val_enc)],
                early_stopping_rounds=early_stopping_rounds,
                verbose=50,
            )

            y_pred = self.le.inverse_transform(self.model.predict(X_val))
            report = classification_report(
                y_val, y_pred, target_names=self.class_names, output_dict=True
            )

            mlflow.log_metric("val_accuracy",    report["accuracy"])
            mlflow.log_metric("val_macro_f1",    report["macro avg"]["f1-score"])
            mlflow.log_metric("val_weighted_f1", report["weighted avg"]["f1-score"])
            mlflow.log_metric("best_iteration",  self.model.best_iteration)
            mlflow.xgboost.log_model(self.model, "xgboost_model")

            log.info(
                f"XGB training done | accuracy={report['accuracy']:.4f} | "
                f"macro-F1={report['macro avg']['f1-score']:.4f} | "
                f"best_iter={self.model.best_iteration}"
            )

    # ------------------------------------------------------------------
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.model.predict(X)
        return self.le.inverse_transform(raw)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)

    # ------------------------------------------------------------------
    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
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
    def feature_importance_df(self, feature_names: list[str]) -> pd.DataFrame:
        importances = self.model.feature_importances_
        df = pd.DataFrame({"feature": feature_names, "importance": importances})
        return df.sort_values("importance", ascending=False)

    # ------------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "label_encoder": self.le}, f)
        log.info(f"XGBoost model saved → {path}")

    @classmethod
    def load(cls, path: str | Path, cfg: dict) -> "XGBoostModel":
        obj = cls(cfg)
        with open(path, "rb") as f:
            bundle = pickle.load(f)
        obj.model = bundle["model"]
        obj.le    = bundle["label_encoder"]
        log.info(f"XGBoost model loaded ← {path}")
        return obj
