import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from fastapi.testclient import TestClient
import sys

# Ensure import paths
sys.path.append(str(Path(__file__).parent.parent))

from src.ingestion.data_ingestion import SchemaValidator, DataIngestionPipeline
from src.preprocessing.preprocessor import DataPreprocessor
from src.features.feature_generator import FeatureGenerator
from src.risk_scoring.risk_meter import RiskScoringEngine
from src.behavior_analysis.behavior_profile import UserBehaviorProfiler
from src.gnn_models.graph_network import FraudGraphBuilder
from src.explainability.shap_explainer import ShapExplainerService
from src.api.main import app

# Create FastAPI TestClient
client = TestClient(app)


# Mock transaction logs fixture
@pytest.fixture
def sample_transactions_df():
    np.random.seed(42)
    records = []
    base_time = datetime.now() - timedelta(days=5)
    
    for i in range(50):
        records.append({
            "transaction_id": f"TX_{1000 + i}",
            "user_id": 1001 if i % 2 == 0 else 1002,
            "merchant_id": 5001 if i % 3 == 0 else 5002,
            "amount": float(10.0 * (i + 1)),
            "timestamp": base_time + timedelta(hours=i),
            "city": "London" if i % 2 == 0 else "Delhi",
            "country": "United Kingdom" if i % 2 == 0 else "India",
            "device_id": "DEV_1" if i % 2 == 0 else "DEV_2",
            "browser": "Chrome",
            "ip_address": "192.168.1.10" if i % 2 == 0 else "192.168.1.20",
            "transaction_type": "purchase",
            "is_fraud": 1 if i in [5, 10, 15] else 0
        })
    return pd.DataFrame(records)


def test_schema_validator():
    """Unit test for Ingestion schema assertions."""
    # Compliant df
    df = pd.DataFrame([{
        "transaction_id": "TXN_1",
        "user_id": 1001,
        "merchant_id": 5001,
        "amount": 250.00,
        "timestamp": datetime.now(),
        "city": "London",
        "country": "United Kingdom",
        "device_id": "DEV_1",
        "browser": "Chrome",
        "ip_address": "192.168.1.1",
        "transaction_type": "purchase"
    }])
    is_valid, errors = SchemaValidator.validate(df)
    assert is_valid
    assert len(errors) == 0

    # Malformed df
    df_bad = pd.DataFrame([{"user_id": "not_an_int"}])
    is_valid_bad, errors_bad = SchemaValidator.validate(df_bad)
    assert not is_valid_bad
    assert any("Missing column" in err for err in errors_bad)


def test_preprocessor(sample_transactions_df):
    """Unit test for scaling and encoding transforms."""
    preprocessor = DataPreprocessor(models_dir="models_test")
    # Fit
    preprocessor.fit(sample_transactions_df)
    # Transform
    df_trans = preprocessor.transform(sample_transactions_df)
    
    assert "amount" in df_trans.columns
    # Check scaling effect (amount column std should be close to 1)
    assert abs(df_trans["amount"].std() - 1.0) < 0.5


def test_feature_generator(sample_transactions_df):
    """Unit test for engineered feature counts."""
    generator = FeatureGenerator()
    generator.fit(sample_transactions_df)
    df_feats = generator.generate_all_features(sample_transactions_df)
    
    # Verify we generated a massive quantity of columns (100+)
    assert len(df_feats.columns) >= 100
    assert "time_since_prev_tx" in df_feats.columns


def test_risk_scoring():
    """Unit test for risk scoring levels (LOW, MEDIUM, HIGH)."""
    engine = RiskScoringEngine(low_threshold=30, medium_threshold=70)
    
    risk_low = engine.calculate_risk(0.15)
    assert risk_low["risk_score"] == 15
    assert risk_low["risk_level"] == "LOW"
    
    risk_med = engine.calculate_risk(0.55)
    assert risk_med["risk_score"] == 55
    assert risk_med["risk_level"] == "MEDIUM"
    
    risk_high = engine.calculate_risk(0.92)
    assert risk_high["risk_score"] == 92
    assert risk_high["risk_level"] == "HIGH"


def test_behavior_analysis(sample_transactions_df):
    """Unit test for baseline behavior anomalies."""
    profiler = UserBehaviorProfiler(spending_multiplier=3.0, min_history_records=2)
    profiler.fit_profiles(sample_transactions_df)
    
    # Test typical spending
    profile_1001 = profiler.profiles.get(1001)
    typical_hour = profile_1001["usual_hours"][0]
    res_typical = profiler.analyze_transaction(1001, 20.00, "London", "DEV_1", typical_hour)
    assert not res_typical["behavior_anomaly"]
    
    # Test outlier spending (multiplier threshold exceeded)
    res_outlier = profiler.analyze_transaction(1001, 1500.00, "London", "DEV_1", typical_hour)
    assert res_outlier["behavior_anomaly"]
    assert "spending average" in res_outlier["reason"]





def test_graph_features(sample_transactions_df):
    """Unit test for centrality and PageRank computations."""
    builder = FraudGraphBuilder()
    G = builder.build_networkx_graph(sample_transactions_df)
    
    assert G.number_of_nodes() > 0
    pr, dc = builder.compute_network_metrics()
    assert len(pr) > 0
    assert len(dc) > 0
    
    # Test fraud rings
    rings = builder.detect_fraud_rings()
    assert isinstance(rings, list)


def test_explainability():
    """Unit test for SHAP explanations."""
    explainer = ShapExplainerService()
    explainer.feature_names = ["amount", "time_since_prev_tx", "user_avg_spend"]
    
    # Mock coefficients for attribution calculations
    exps = explainer.explain_instance(np.array([[2.5, 0.4, 0.9]]))
    assert len(exps) == 3
    assert exps[0][2] > 0.0 # Percentage check


# FastAPI integration client routes test
def test_api_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_api_predict():
    payload = {
        "transaction_id": "TX_TEST_99",
        "user_id": 1002,
        "merchant_id": 5003,
        "amount": 25.00,
        "timestamp": datetime.now().isoformat(),
        "city": "London",
        "country": "United Kingdom",
        "device_id": "DEV_102",
        "browser": "Chrome",
        "ip_address": "192.168.1.15",
        "transaction_type": "purchase"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "risk_score" in data
    assert "risk_level" in data
    assert "is_fraud" in data
    assert "shap_explanation" in data


def test_api_dataset_explorer():
    response = client.get("/dataset-explorer")
    assert response.status_code == 200
    data = response.json()
    assert "total_records" in data
    assert "imbalance_ratio" in data
    assert "split_train" in data


def test_api_model_comparison():
    response = client.get("/model-comparison")
    assert response.status_code == 200
    data = response.json()
    assert "best_model" in data
    assert "models" in data
    assert len(data["models"]) > 0


def test_api_ground_truth():
    response = client.get("/ground-truth")
    assert response.status_code == 200
    data = response.json()
    assert "confusion_matrix" in data
    assert "predictions_feed" in data
    assert "tp" in data["confusion_matrix"]


def test_api_graph_stats():
    response = client.get("/graph-stats")
    assert response.status_code == 200
    data = response.json()
    assert "nodes_count" in data
    assert "edges_count" in data
    assert "connected_components" in data
    assert "average_degree_centrality" in data
    assert "fraud_connected_nodes" in data


def test_api_model_monitoring():
    response = client.get("/model-monitoring")
    assert response.status_code == 200
    data = response.json()
    assert "train_accuracy" in data
    assert "roc_curve" in data
    assert "prediction_count" in data
    assert "avg_fraud_probability" in data


def test_api_user_history():
    response = client.get("/user-history/1002")
    assert response.status_code == 200
    data = response.json()
    assert "transactions" in data
    assert "stats" in data
    assert "avg_spend" in data["stats"]

