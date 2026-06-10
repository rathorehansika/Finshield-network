import sys
from pathlib import Path
import pandas as pd
import numpy as np

ROOT_DIR = Path("d:/01_My_Work/SUMMER-PROJECTS/FRAUD-DETECTION/finshield_network")
sys.path.append(str(ROOT_DIR))

# Import main and trigger bootstrap if needed
import src.api.main as main
from src.api.main import SERVICES, TransactionRequest
from src.ml_models.baseline_models import PlattCalibrator

# Let's inspect the profiles
profiles = {
    "typical": {
        "txn_id": "TXN_458902",
        "user_id": 1002,
        "merchant_id": 5003,
        "amount": 45.90,
        "currency": "USD",
        "city": "London",
        "country": "United Kingdom",
        "device_id": "DEV_102",
        "browser": "Chrome",
        "ip_address": "192.168.1.15",
        "transaction_type": "purchase"
    },
    "travel": {
        "txn_id": "TXN_208491",
        "user_id": 1010,
        "merchant_id": 5007,
        "amount": 2450.00,
        "currency": "USD",
        "city": "Tokyo",
        "country": "Japan",
        "device_id": "DEV_120",
        "browser": "Safari",
        "ip_address": "185.220.101.99",
        "transaction_type": "purchase"
    },
    "risk": {
        "txn_id": "TXN_992104",
        "user_id": 1045,
        "merchant_id": 5019,
        "amount": 6800.00,
        "currency": "USD",
        "city": "New York",
        "country": "United States",
        "device_id": "NEW_DEV_9821",
        "browser": "Firefox",
        "ip_address": "45.72.90.10",
        "transaction_type": "transfer"
    }
}

# Fetch the validation set to fit calibrators for each model
df_engineered = SERVICES["feature_gen"].generate_all_features(main.RAW_DF)
df_trans = SERVICES["preprocessor"].transform(df_engineered)
X = df_trans[SERVICES["feature_cols"]].fillna(0).values
y = df_trans["is_fraud"].values
val_idx = int(len(X) * 0.9)
train_idx = int(len(X) * 0.8)
X_val, y_val = X[train_idx:val_idx], y[train_idx:val_idx]

import src.api.main as api_main
trainer = api_main.trainer if hasattr(api_main, "trainer") else None
if not trainer:
    # Look in the system or construct it
    from src.ml_models.baseline_models import BaselineModelTrainer
    import yaml
    with open(ROOT_DIR / "configs/config.yaml") as f:
        config = yaml.safe_load(f)
    trainer = BaselineModelTrainer(config.get("models", {}), models_dir=str(ROOT_DIR / "models"))
    trainer.train_all(X[:train_idx], y[:train_idx], X_val, y_val)

for model_name, model in trainer.models.items():
    print(f"\n================ MODEL: {model_name} ================")
    # Fit a Platt calibrator for this model on validation predictions
    val_probs = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else model.predict(X_val)
    calibrator = PlattCalibrator().fit(val_probs, y_val)
    
    for name, tx in profiles.items():
        engineered_tx = SERVICES["feature_gen"].transform_single(tx)
        df_single = pd.DataFrame([engineered_tx])
        df_trans_single = SERVICES["preprocessor"].transform(df_single)
        X_row = df_trans_single[SERVICES["feature_cols"]].fillna(0).values
        
        raw_ml_prob = float(model.predict_proba(X_row)[0, 1])
        ml_prob = calibrator.calibrate(raw_ml_prob)
        
        print(f"Preset: {name}")
        print(f"  Raw ML Prob: {raw_ml_prob:.4f}")
        print(f"  Calibrated Prob: {ml_prob:.4f}")
