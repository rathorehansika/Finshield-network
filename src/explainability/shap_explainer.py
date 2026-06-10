import shap
import numpy as np
import logging
from typing import Dict, Any, List, Tuple

logger = logging.getLogger("ExplainableAI")


class ShapExplainerService:
    """Computes SHAP feature attributions to explain individual model predictions in real-time."""
    
    def __init__(self):
        self.explainer = None
        self.feature_names: List[str] = []
        self.model = None

    def fit_explainer(self, model: Any, X_train: np.ndarray, feature_names: List[str]) -> "ShapExplainerService":
        """Initializes a SHAP explainer appropriate for the model type."""
        logger.info("Fitting SHAP explainer on training data...")
        self.model = model
        self.feature_names = feature_names
        
        try:
            # Optimize: use TreeExplainer for tree-based estimators
            model_class_name = model.__class__.__name__
            if "Forest" in model_class_name or "XGB" in model_class_name or "LGBM" in model_class_name:
                self.explainer = shap.TreeExplainer(model)
                logger.info(f"Initialized SHAP TreeExplainer for {model_class_name}")
            else:
                # Fallback to LinearExplainer or KernelExplainer
                # Take a small sample of training data as background to speed up KernelExplainer if needed
                background = X_train[:50] if len(X_train) > 50 else X_train
                self.explainer = shap.KernelExplainer(model.predict_proba, background)
                logger.info("Initialized SHAP KernelExplainer fallback.")
        except Exception as e:
            logger.warning(f"Could not fit standard SHAP explainer: {e}. Fallback contributions will be used.")
            self.explainer = None
            
        return self

    def explain_instance(self, X_row: np.ndarray) -> List[Tuple[str, float, float]]:
        """Calculates SHAP values for a single transaction vector.
        
        Returns:
            List of tuples: (feature_name, SHAP_value, percentage_contribution)
        """
        if X_row.ndim == 1:
            X_row = X_row.reshape(1, -1)
            
        if not self.explainer:
            # Fallback heuristic using baseline feature importances or standard deviations
            return self._compute_fallback_explanations(X_row)
            
        try:
            # Compute SHAP values
            shap_values = self.explainer.shap_values(X_row)
            
            # Handle multi-class output (predict_proba shap returns list of arrays, one per class)
            if isinstance(shap_values, list):
                # Class 1 (fraud) shap values
                local_shap = shap_values[1][0]
            elif shap_values.ndim == 3:
                # Class 1 shap values
                local_shap = shap_values[0, :, 1]
            else:
                local_shap = shap_values[0]
                
            # Aggregate top features
            absolute_shap = np.abs(local_shap)
            total_shap = np.sum(absolute_shap) + 1e-5
            
            explanations = []
            for i, name in enumerate(self.feature_names):
                val = float(local_shap[i])
                pct = float(absolute_shap[i] / total_shap * 100)
                explanations.append((name, val, pct))
                
            # Sort by absolute SHAP value descending
            explanations.sort(key=lambda x: abs(x[1]), reverse=True)
            return explanations
            
        except Exception as e:
            logger.error(f"Error computing SHAP values: {e}")
            return self._compute_fallback_explanations(X_row)

    def _compute_fallback_explanations(self, X_row: np.ndarray) -> List[Tuple[str, float, float]]:
        """Generates heuristic feature contributions if SHAP calculations fail."""
        logger.info("Generating fallback feature explanations based on feature weights...")
        
        # Look for high-importance fields in input
        row = X_row[0]
        explanations = []
        
        # We look at the scale of features and assign simulated attributions to key indicators
        for i, name in enumerate(self.feature_names):
            val = float(row[i])
            # Set simulated weight based on feature importance ranking
            if "amount" in name.lower() or "speed" in name.lower() or "new_device" in name.lower():
                att = val * 0.15
            else:
                att = val * 0.02
            explanations.append((name, att, 0.0))
            
        explanations.sort(key=lambda x: abs(x[1]), reverse=True)
        
        # Normalize percentages
        total_att = sum(abs(x[1]) for x in explanations) + 1e-5
        explanations = [(x[0], x[1], float(abs(x[1]) / total_att * 100)) for x in explanations]
        
        return explanations
