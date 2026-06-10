from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from typing import Optional, Dict, Any, List
from datetime import datetime
import uvicorn
import logging
import time
import pandas as pd
import numpy as np
import networkx as nx
from pathlib import Path
import sys

# Ensure project root in python path
ROOT_DIR = Path(__file__).parent.parent.parent
sys.path.append(str(ROOT_DIR))

from src.ingestion.data_ingestion import DataIngestionPipeline
from src.preprocessing.preprocessor import DataPreprocessor
from src.features.feature_generator import FeatureGenerator
from src.ml_models.baseline_models import BaselineModelTrainer, PlattCalibrator
from src.risk_scoring.risk_meter import RiskScoringEngine

# Global state placeholders for dashboard analytics
DATASET_STATS = {}
MODEL_COMPARISON = {}
GROUND_TRUTH = {}
MODEL_MONITORING = {}
RAW_DF = None
from src.behavior_analysis.behavior_profile import UserBehaviorProfiler
from src.gnn_models.graph_network import FraudGraphBuilder
from src.explainability.shap_explainer import ShapExplainerService

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("FinShieldAPI")

def safe_parse_dt(val) -> datetime:
    if isinstance(val, str):
        return datetime.fromisoformat(val).replace(tzinfo=None)
    if hasattr(val, "replace"):
        return val.replace(tzinfo=None)
    return datetime.now()

# Global engine states
SERVICES = {
    "preprocessor": DataPreprocessor(models_dir=str(ROOT_DIR / "models")),
    "feature_gen": FeatureGenerator(),
    "risk_scoring": RiskScoringEngine(),
    "behavior": UserBehaviorProfiler(),
    "graph": FraudGraphBuilder(),
    "explainer": ShapExplainerService(),
    "model": None,
    "feature_cols": []
}

# Monitoring metrics
METRICS = {
    "total_requests": 0,
    "fraud_detected": 0,
    "latencies_ms": [],
    "probabilities": [],
    "api_requests": {
        "/predict": 0,
        "/risk-score": 0,
        "/behavior-analysis": 0
    }
}

def bootstrap_system():
    """Generates synthetic data and trains models if checkpoints are missing."""
    global DATASET_STATS, MODEL_COMPARISON, GROUND_TRUTH, MODEL_MONITORING, RAW_DF
    logger.info("Initializing FinShield Network MLOps bootstrap process...")
    models_dir = ROOT_DIR / "models"
    config_path = ROOT_DIR / "configs/config.yaml"
    
    # Load configuration
    import yaml
    with open(config_path) as f:
        config = yaml.safe_load(f)
        
    ingestion = DataIngestionPipeline(
        raw_dir=str(ROOT_DIR / "data/raw"),
        processed_dir=str(ROOT_DIR / "data/processed")
    )
    
    # 1. Ensure Raw Data
    raw_file = ROOT_DIR / "data/raw/transactions.csv"
    if not raw_file.exists():
        logger.info("Raw transaction logs not found. Generating default synthetic dataset...")
        ingestion.generate_synthetic_data(n_records=6000)
        
    # 2. Run Ingestion Pipeline
    logger.info("Ingesting raw transactions...")
    df_cleaned = ingestion.run_pipeline("transactions.csv")
    RAW_DF = df_cleaned.copy()
    
    # 3. Fit features
    logger.info("Fitting feature generators...")
    SERVICES["feature_gen"].fit(df_cleaned)
    df_engineered = SERVICES["feature_gen"].generate_all_features(df_cleaned)
    
    # Identify feature columns
    exclude = ["transaction_id", "timestamp", "city", "country", "is_fraud"]
    feature_cols = [c for c in df_engineered.columns if c not in exclude]
    SERVICES["feature_cols"] = feature_cols
    
    # 4. Preprocess scaling and encoding
    logger.info("Fitting data preprocessor...")
    df_trans = SERVICES["preprocessor"].fit_transform(df_engineered)
    SERVICES["preprocessor"].save_artifacts()
    
    # Split datasets (80/10/10)
    y = df_trans["is_fraud"].values
    X = df_trans[feature_cols].fillna(0).values
    
    train_idx = int(len(X) * 0.8)
    val_idx = int(len(X) * 0.9)
    X_train, X_val, X_test = X[:train_idx], X[train_idx:val_idx], X[val_idx:]
    y_train, y_val, y_test = y[:train_idx], y[train_idx:val_idx], y[val_idx:]
    
    # 5. Train Baseline Classifiers on Train, validate on Val
    logger.info("Fitting baseline classifiers...")
    trainer = BaselineModelTrainer(config.get("models", {}), models_dir=str(models_dir))
    best_name, comparison = trainer.train_all(X_train, y_train, X_val, y_val)
    trainer.save_best_model()
    
    SERVICES["model"] = trainer.best_model
    
    # 6. Fit Platt Calibrator on validation predictions for strict out-of-fold correctness
    logger.info("Fitting Platt Calibrator on validation predictions...")
    val_raw_probs = trainer.best_model.predict_proba(X_val)[:, 1] if hasattr(trainer.best_model, "predict_proba") else trainer.best_model.predict(X_val)
    calibrator = PlattCalibrator()
    calibrator.fit(val_raw_probs, y_val)
    SERVICES["calibrator"] = calibrator
    
    # Save Platt Calibrator
    import joblib
    calibrator_path = models_dir / "platt_calibrator.pkl"
    joblib.dump(calibrator, calibrator_path)
    logger.info(f"Saved Platt calibrator to {calibrator_path}")
    
    # 7. Evaluate baseline models on Test Set for Model Comparison
    logger.info("Evaluating all baseline models on test split...")
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    test_comparison = {}
    for name, model in trainer.models.items():
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else preds
        test_comparison[name] = {
            "Accuracy": float(accuracy_score(y_test, preds)),
            "Precision": float(precision_score(y_test, preds, zero_division=0)),
            "Recall": float(recall_score(y_test, preds, zero_division=0)),
            "F1": float(f1_score(y_test, preds, zero_division=0)),
            "ROC-AUC": float(roc_auc_score(y_test, probs))
        }
        
    MODEL_COMPARISON = {
        "best_model": best_name,
        "models": [
            {
                "name": name,
                "Accuracy": metrics["Accuracy"],
                "Precision": metrics["Precision"],
                "Recall": metrics["Recall"],
                "F1": metrics["F1"],
                "ROC-AUC": metrics["ROC-AUC"]
            }
            for name, metrics in test_comparison.items()
        ]
    }
    
    # 8. Compute Dataset Explorer stats
    total_count = len(df_trans)
    fraud_count = int(df_trans["is_fraud"].sum())
    clean_count = total_count - fraud_count
    imbalance_ratio = float(fraud_count / total_count) if total_count > 0 else 0.0
    
    DATASET_STATS = {
        "total_records": total_count,
        "fraud_records": fraud_count,
        "clean_records": clean_count,
        "features_dim": len(SERVICES["feature_cols"]),
        "split_train": len(X_train),
        "split_val": len(X_val),
        "split_test": len(X_test),
        "imbalance_ratio": imbalance_ratio
    }
    
    # 9. Compute Ground Truth (Confusion Matrix) and Validation feed on Test Split
    from sklearn.metrics import confusion_matrix
    test_raw_probs = trainer.best_model.predict_proba(X_test)[:, 1] if hasattr(trainer.best_model, "predict_proba") else trainer.best_model.predict(X_test)
    test_cal_probs = np.array([calibrator.calibrate(p) for p in test_raw_probs])
    test_preds = (test_cal_probs > 0.5).astype(int)
    
    cm = confusion_matrix(y_test, test_preds)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn = int(cm[0, 0]) if cm.shape[0] > 0 else 0
        fp = 0
        fn = 0
        tp = 0
        
    predictions_feed = []
    for idx in range(max(0, len(X_test) - 20), len(X_test)):
        global_idx = val_idx + idx
        tx_id = df_trans.iloc[global_idx]["transaction_id"]
        actual = int(y_test[idx])
        predicted = int(test_preds[idx])
        prob = float(test_cal_probs[idx])
        predictions_feed.append({
            "transaction_id": tx_id,
            "actual": actual,
            "predicted": predicted,
            "probability": prob,
            "result": "CORRECT" if actual == predicted else "INCORRECT"
        })
        
    GROUND_TRUTH = {
        "confusion_matrix": {
            "tp": int(tp),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn)
        },
        "predictions_feed": predictions_feed
    }
    
    # 10. Compute Model Monitoring performance curves and drift
    from sklearn.metrics import roc_curve
    train_preds = trainer.best_model.predict(X_train)
    train_acc = float(accuracy_score(y_train, train_preds))
    test_acc = float(accuracy_score(y_test, test_preds))
    
    fpr, tpr, _ = roc_curve(y_test, test_raw_probs)
    indices = np.linspace(0, len(fpr) - 1, 10, dtype=int)
    roc_coords = [
        {"fpr": float(fpr[i]), "tpr": float(tpr[i])}
        for i in indices
    ]
    
    train_f1 = float(f1_score(y_train, train_preds, zero_division=0))
    test_f1 = float(f1_score(y_test, test_preds, zero_division=0))
    drift_score = abs(train_f1 - test_f1)
    drift_flag = drift_score > 0.15
    
    MODEL_MONITORING = {
        "train_accuracy": train_acc,
        "test_accuracy": test_acc,
        "roc_curve": roc_coords,
        "drift_score": drift_score,
        "drift_detected": drift_flag
    }
    
    # 11. Fit other profilers and explainers
    logger.info("Fitting user behavior history...")
    SERVICES["behavior"].fit_profiles(df_cleaned)
    SERVICES["graph"].build_networkx_graph(df_cleaned)
    SERVICES["graph"].compute_network_metrics()
    SERVICES["explainer"].fit_explainer(SERVICES["model"], X_train, feature_cols)
    
    logger.info("Bootstrapping complete. FinShield models fully loaded.")


# Initialize service state on module import to guarantee readiness for unit tests and serving
try:
    bootstrap_system()
except Exception as e:
    logger.error(f"Error during system bootstrap: {e}")


app = FastAPI(
    title="FinShield Network API",
    description="Futuristic GNN & ML Financial Fraud Detection Backend Interface",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request and Response Schemas
class TransactionRequest(BaseModel):
    transaction_id: Optional[str] = Field(None, description="Unique Transaction ID")
    user_id: int = Field(..., description="User Account ID")
    merchant_id: int = Field(..., description="Merchant Entity ID")
    amount: float = Field(..., description="Transaction Amount in USD")
    timestamp: Optional[str] = Field(None, description="ISO-8601 Timestamp String")
    city: str = Field(..., description="Transaction City")
    country: Optional[str] = Field("UNKNOWN", description="Transaction Country")
    device_id: str = Field(..., description="Device Fingerprint Identifier")
    browser: str = Field(..., description="Client Browser")
    ip_address: str = Field(..., description="Client IP Address")
    transaction_type: str = Field("purchase", description="Type (purchase, transfer, etc.)")


# API Endpoints
@app.post("/predict")
async def predict(tx: TransactionRequest):
    METRICS["total_requests"] += 1
    METRICS["api_requests"]["/predict"] += 1
    start_time = time.time()
    
    try:
        tx_dict = tx.model_dump()
        tx_id = tx_dict.get("transaction_id") or f"TXN_{int(time.time()*1000)}"
        
        # 1. Feature engineering transform for ML inference
        engineered_tx = SERVICES["feature_gen"].transform_single(tx_dict)
        df_single = pd.DataFrame([engineered_tx])
        
        # Preprocessing scale & encode
        df_trans = SERVICES["preprocessor"].transform(df_single)
        X_row = df_trans[SERVICES["feature_cols"]].fillna(0).values
        
        # ML Inference Probability
        raw_ml_prob = float(SERVICES["model"].predict_proba(X_row)[0, 1])
        ml_prob = SERVICES["calibrator"].calibrate(raw_ml_prob)
        
        risk_metrics = SERVICES["risk_scoring"].calculate_risk(ml_prob)
        is_fraud = ml_prob > 0.5
        
        if is_fraud:
            METRICS["fraud_detected"] += 1
            
        METRICS["probabilities"].append(ml_prob)
        if len(METRICS["probabilities"]) > 1000:
            METRICS["probabilities"].pop(0)
            
        # Graph analysis checks
        graph_risk = SERVICES["graph"].evaluate_merchant_risk(tx.merchant_id)
        
        # XAI Explanations
        shap_explanations = SERVICES["explainer"].explain_instance(X_row)
        
        # Get user profile details for frontend visualization
        user_profile_data = None
        behavior_profiler = SERVICES.get("behavior")
        if behavior_profiler and tx.user_id in behavior_profiler.profiles:
            p = behavior_profiler.profiles[tx.user_id]
            user_profile_data = {
                "avg_spend": float(p.get("avg_spend", 0.0)),
                "usual_cities": [str(c) for c in p.get("usual_cities", [])],
                "usual_hours": [int(h) for h in p.get("usual_hours", [])],
                "usual_devices": [str(d) for d in p.get("usual_devices", [])],
                "history_count": int(p.get("history_count", 0))
            }

        # Update metrics latency
        latency = (time.time() - start_time) * 1000
        METRICS["latencies_ms"].append(latency)
        if len(METRICS["latencies_ms"]) > 1000:
            METRICS["latencies_ms"].pop(0)
            
        return {
            "transaction_id": tx_id,
            "fraud_probability": ml_prob,
            "risk_score": risk_metrics["risk_score"],
            "risk_level": risk_metrics["risk_level"],
            "is_fraud": is_fraud,
            "merchant_graph_risk": graph_risk,
            "shap_explanation": shap_explanations[:10],
            "user_profile": user_profile_data,
            "latency_ms": latency
        }
    except Exception as e:
        logger.error(f"Error predicting transaction: {e}")
        raise HTTPException(status_code=500, detail=str(e))



@app.post("/risk-score")
async def risk_score(tx: TransactionRequest):
    METRICS["total_requests"] += 1
    METRICS["api_requests"]["/risk-score"] += 1
    try:
        res = await predict(tx)
        return {
            "risk_score": res["risk_score"],
            "risk_level": res["risk_level"]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/behavior-analysis")
async def behavior_analysis(tx: TransactionRequest):
    METRICS["total_requests"] += 1
    METRICS["api_requests"]["/behavior-analysis"] += 1
    try:
        hour = safe_parse_dt(tx.timestamp).hour if tx.timestamp else datetime.now().hour
        res = SERVICES["behavior"].analyze_transaction(tx.user_id, tx.amount, tx.city, tx.device_id, hour)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/dataset-explorer")
async def get_dataset_explorer():
    return DATASET_STATS

@app.get("/model-comparison")
async def get_model_comparison():
    return MODEL_COMPARISON

@app.get("/ground-truth")
async def get_ground_truth():
    return GROUND_TRUTH

@app.get("/graph-stats")
async def get_graph_stats():
    graph_builder = SERVICES["graph"]
    G = graph_builder.G
    if not G or G.number_of_nodes() == 0:
        return {
            "nodes_count": 0,
            "edges_count": 0,
            "connected_components": 0,
            "average_degree_centrality": 0.0,
            "fraud_connected_nodes": 0
        }
    
    nodes_count = G.number_of_nodes()
    edges_count = G.number_of_edges()
    
    # Compute connected components
    cc_count = nx.number_connected_components(G)
    
    # Compute degree centrality
    deg_cent = nx.degree_centrality(G)
    avg_deg_cent = float(np.mean(list(deg_cent.values()))) if deg_cent else 0.0
    
    # Compute fraud-connected nodes (nodes that are either fraudulent or adjacent to a fraudulent node)
    fraud_nodes = {n for n in G.nodes() if G.nodes[n].get("is_fraud") == 1}
    fraud_connected_nodes = set()
    for fn in fraud_nodes:
        fraud_connected_nodes.add(fn)
        fraud_connected_nodes.update(G.neighbors(fn))
    
    return {
        "nodes_count": nodes_count,
        "edges_count": edges_count,
        "connected_components": cc_count,
        "average_degree_centrality": avg_deg_cent,
        "fraud_connected_nodes": len(fraud_connected_nodes)
    }

@app.get("/model-monitoring")
async def get_model_monitoring():
    total_reqs = METRICS["total_requests"]
    avg_prob = float(np.mean(METRICS["probabilities"])) if METRICS.get("probabilities") else 0.0
    
    return {
        "train_accuracy": MODEL_MONITORING["train_accuracy"],
        "test_accuracy": MODEL_MONITORING["test_accuracy"],
        "prediction_count": total_reqs,
        "avg_fraud_probability": avg_prob,
        "roc_curve": MODEL_MONITORING["roc_curve"]
    }

@app.get("/user-history/{user_id}")
async def get_user_history(user_id: int):
    global RAW_DF
    if RAW_DF is None or user_id not in RAW_DF["user_id"].values:
        return {
            "transactions": [],
            "stats": {
                "avg_spend": 0.0,
                "min_spend": 0.0,
                "max_spend": 0.0,
                "std_dev": 0.0
            }
        }
    
    user_txs = RAW_DF[RAW_DF["user_id"] == user_id].sort_values("timestamp", ascending=False)
    last_20 = user_txs.head(20)
    
    records = []
    for _, row in last_20.iterrows():
        records.append({
            "transaction_id": row["transaction_id"],
            "merchant_id": int(row["merchant_id"]),
            "amount": float(row["amount"]),
            "timestamp": row["timestamp"].isoformat() if hasattr(row["timestamp"], "isoformat") else str(row["timestamp"]),
            "city": row["city"],
            "device_id": row["device_id"],
            "is_fraud": int(row.get("is_fraud", 0))
        })
        
    amounts = user_txs["amount"].values
    stats = {
        "avg_spend": float(np.mean(amounts)),
        "min_spend": float(np.min(amounts)),
        "max_spend": float(np.max(amounts)),
        "std_dev": float(np.std(amounts))
    }
    return {
        "transactions": records,
        "stats": stats
    }


@app.get("/health")
async def health():
    avg_latency = float(np.mean(METRICS["latencies_ms"])) if METRICS["latencies_ms"] else 0.0
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "total_requests": METRICS["total_requests"],
        "fraud_rate": float(METRICS["fraud_detected"] / (METRICS["total_requests"] + 1e-5)),
        "avg_latency_ms": avg_latency,
        "models_loaded": 1 if SERVICES["model"] else 0,
        "active_features_count": len(SERVICES["feature_cols"])
    }


@app.get("/metrics")
async def get_metrics():
    avg_latency = float(np.mean(METRICS["latencies_ms"])) if METRICS["latencies_ms"] else 0.0
    return {
        "total_requests": METRICS["total_requests"],
        "fraud_count": METRICS["fraud_detected"],
        "fraud_rate": float(METRICS["fraud_detected"] / (METRICS["total_requests"] + 1e-5)),
        "avg_latency_ms": avg_latency,
        "api_requests": METRICS["api_requests"]
    }

# Serve cyber-bento static dashboard assets
static_dir = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
async def serve_dashboard():
    return FileResponse(static_dir / "index.html")


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
