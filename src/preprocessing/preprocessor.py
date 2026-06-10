import pandas as pd
import numpy as np
import logging
import joblib
from pathlib import Path
from typing import Dict, Any, List, Optional
from sklearn.preprocessing import StandardScaler, LabelEncoder

logger = logging.getLogger("Preprocessing")


class DataPreprocessor:
    """Handles scaling of numerical columns, encoding of categorical features, and outlier control."""
    
    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.scaler = StandardScaler()
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.numerical_cols = ["amount"]
        self.categorical_cols = ["browser", "device_id", "ip_address", "transaction_type"]

    def handle_outliers_iqr(self, df: pd.DataFrame, col: str, threshold: float = 100.0) -> pd.DataFrame:
        """Clamps numerical outliers using IQR range bounds (Winsorization)."""
        df_copy = df.copy()
        q1 = df_copy[col].quantile(0.25)
        q3 = df_copy[col].quantile(0.75)
        iqr = q3 - q1
        
        lower_bound = q1 - threshold * iqr
        upper_bound = q3 + threshold * iqr
        
        df_copy[col] = df_copy[col].clip(lower=lower_bound, upper=upper_bound)
        logger.info(f"Clamped outliers for '{col}' inside [{lower_bound:.2f}, {upper_bound:.2f}]")
        return df_copy

    def fit(self, df: pd.DataFrame) -> "DataPreprocessor":
        """Fits numerical scalers and categorical encoders on training data."""
        logger.info("Fitting numerical scaler on: %s", self.numerical_cols)
        # Handle outliers on numericals before scaling
        df_clean = df.copy()
        for col in self.numerical_cols:
            df_clean = self.handle_outliers_iqr(df_clean, col)
            
        self.scaler.fit(df_clean[self.numerical_cols])
        
        logger.info("Fitting label encoders on: %s", self.categorical_cols)
        for col in self.categorical_cols:
            le = LabelEncoder()
            # Feed 'UNKNOWN' as a fallback level to handle unseen labels during transform
            unique_vals = list(df_clean[col].astype(str).unique())
            if "UNKNOWN" not in unique_vals:
                unique_vals.append("UNKNOWN")
            le.fit(unique_vals)
            self.label_encoders[col] = le
            
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transforms columns using fitted scalers and encoders, mapping unseen categories to UNKNOWN."""
        df_trans = df.copy()
        
        # Scale numericals
        for col in self.numerical_cols:
            df_trans = self.handle_outliers_iqr(df_trans, col)
        df_trans[self.numerical_cols] = self.scaler.transform(df_trans[self.numerical_cols])
        
        # Encode categoricals
        for col in self.categorical_cols:
            le = self.label_encoders[col]
            classes = set(le.classes_)
            
            # Map unseen values to 'UNKNOWN'
            df_trans[col] = df_trans[col].astype(str).apply(
                lambda x: x if x in classes else "UNKNOWN"
            )
            df_trans[col] = le.transform(df_trans[col])
            
        logger.info("Finished preprocessor transform transformations.")
        return df_trans

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Helper to fit and transform simultaneously."""
        return self.fit(df).transform(df)

    def save_artifacts(self) -> None:
        """Saves fitted scalers and encoders to pickle files in model registry."""
        scaler_path = self.models_dir / "preprocessor_scaler.pkl"
        encoder_path = self.models_dir / "preprocessor_encoders.pkl"
        
        joblib.dump(self.scaler, scaler_path)
        joblib.dump(self.label_encoders, encoder_path)
        logger.info(f"Saved preprocessor artifacts to {scaler_path} and {encoder_path}")

    def load_artifacts(self) -> None:
        """Loads fitted preprocessing artifacts."""
        scaler_path = self.models_dir / "preprocessor_scaler.pkl"
        encoder_path = self.models_dir / "preprocessor_encoders.pkl"
        
        if not scaler_path.exists() or not encoder_path.exists():
            raise FileNotFoundError("Preprocessing artifacts not found in models registry.")
            
        self.scaler = joblib.load(scaler_path)
        self.label_encoders = joblib.load(encoder_path)
        logger.info("Loaded preprocessor artifacts successfully.")
