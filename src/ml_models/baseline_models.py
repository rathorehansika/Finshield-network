import pandas as pd
import numpy as np
import logging
import joblib
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

logger = logging.getLogger("BaselineModels")


class BaselineModelTrainer:
    """Manages the training, evaluation, comparison, and persistence of ML baseline classifiers."""
    
    def __init__(self, config: Dict[str, Any], models_dir: str = "models"):
        self.config = config
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
        self.models = {
            "RandomForest": RandomForestClassifier(
                n_estimators=config.get("random_forest", {}).get("n_estimators", 100),
                max_depth=config.get("random_forest", {}).get("max_depth", 12),
                min_samples_split=config.get("random_forest", {}).get("min_samples_split", 5),
                class_weight="balanced",
                random_state=42
            ),
            "LightGBM": LGBMClassifier(
                n_estimators=config.get("lightgbm", {}).get("n_estimators", 150),
                max_depth=config.get("lightgbm", {}).get("max_depth", 6),
                learning_rate=config.get("lightgbm", {}).get("learning_rate", 0.05),
                subsample=config.get("lightgbm", {}).get("subsample", 0.8),
                class_weight="balanced",
                random_state=42,
                verbose=-1
            ),
            "XGBoost": XGBClassifier(
                n_estimators=config.get("xgboost", {}).get("n_estimators", 150),
                max_depth=config.get("xgboost", {}).get("max_depth", 6),
                learning_rate=config.get("xgboost", {}).get("learning_rate", 0.05),
                subsample=config.get("xgboost", {}).get("subsample", 0.8),
                colsample_bytree=config.get("xgboost", {}).get("colsample_bytree", 0.8),
                random_state=42,
                eval_metric="logloss",
                scale_pos_weight=30
            ),
            "LogisticRegression": LogisticRegression(
                C=config.get("logistic_regression", {}).get("C", 1.0),
                max_iter=config.get("logistic_regression", {}).get("max_iter", 1000),
                solver=config.get("logistic_regression", {}).get("solver", "lbfgs"),
                class_weight="balanced",
                random_state=42
            )
        }
        self.results: Dict[str, Dict[str, float]] = {}
        self.best_model_name: Optional[str] = None
        self.best_model: Any = None

    def train_and_evaluate(self, model_name: str, X_train: np.ndarray, y_train: np.ndarray, 
                           X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Fits a specific model, runs evaluation, and stores performance metrics."""
        model = self.models.get(model_name)
        if model is None:
            raise ValueError(f"Model {model_name} is not recognized.")
            
        logger.info(f"Training {model_name}...")
        model.fit(X_train, y_train)
        
        # Predict
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else preds
        
        # Calculate metrics
        metrics = {
            "Accuracy": float(accuracy_score(y_test, preds)),
            "Precision": float(precision_score(y_test, preds, zero_division=0)),
            "Recall": float(recall_score(y_test, preds, zero_division=0)),
            "F1": float(f1_score(y_test, preds, zero_division=0)),
            "ROC-AUC": float(roc_auc_score(y_test, probs))
        }
        
        logger.info(f"{model_name} Results -> Accuracy: {metrics['Accuracy']:.4f}, F1: {metrics['F1']:.4f}, ROC-AUC: {metrics['ROC-AUC']:.4f}")
        return metrics

    def train_all(self, X_train: np.ndarray, y_train: np.ndarray, 
                  X_test: np.ndarray, y_test: np.ndarray) -> Tuple[str, Dict[str, Dict[str, float]]]:
        """Trains and compares all baseline classifiers, identifying the best overall model."""
        import traceback
        self.results = {}
        for name in self.models.keys():
            try:
                metrics = self.train_and_evaluate(name, X_train, y_train, X_test, y_test)
                self.results[name] = metrics
            except Exception as e:
                logger.error(f"Failed to train model {name}: {e}\n{traceback.format_exc()}")
                
        # Find best model based on F1-score (harmonic mean of precision and recall)
        best_f1 = -1.0
        for name, metrics in self.results.items():
            if metrics["F1"] > best_f1:
                best_f1 = metrics["F1"]
                self.best_model_name = name
                self.best_model = self.models[name]
                
        logger.info(f"Model comparison complete. Best baseline classifier is: {self.best_model_name} with F1-score of {best_f1:.4f}")
        return self.best_model_name, self.results

    def save_best_model(self) -> None:
        """Serializes the best performing model weights to the models directory."""
        if not self.best_model:
            raise ValueError("No trained models exist. Run train_all first.")
            
        output_path = self.models_dir / self.config.get("best_model_name", "best_model.pkl")
        joblib.dump(self.best_model, output_path)
        logger.info(f"Saved best model ({self.best_model_name}) to {output_path}")

    def load_best_model(self) -> Any:
        """Loads the saved best model artifact."""
        model_path = self.models_dir / self.config.get("best_model_name", "best_model.pkl")
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
            
        self.best_model = joblib.load(model_path)
        logger.info(f"Loaded best model from {model_path}")
        return self.best_model


class PlattCalibrator:
    """Calibrates classifier probability outputs using Platt Scaling (logistic regression)."""
    
    def __init__(self):
        self.calibrator = LogisticRegression(C=9999.0, class_weight="balanced", solver="lbfgs", max_iter=1000)
        self.is_fitted = False

    def fit(self, probs: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        """Fits calibration curve on predicted probabilities and ground truth labels."""
        X = probs.reshape(-1, 1)
        self.calibrator.fit(X, y)
        self.is_fitted = True
        return self

    def calibrate(self, prob: float) -> float:
        """Maps a raw probability value to a calibrated probability score."""
        if not self.is_fitted:
            return prob
        X = np.array([[prob]])
        return float(self.calibrator.predict_proba(X)[0, 1])

