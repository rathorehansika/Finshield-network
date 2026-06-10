import yaml
import logging
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add project directories to sys path
sys.path.append(str(Path(__file__).parent))

from src.ingestion.data_ingestion import DataIngestionPipeline
from src.preprocessing.preprocessor import DataPreprocessor
from src.features.feature_generator import FeatureGenerator
from src.ml_models.baseline_models import BaselineModelTrainer

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("TrainingPipeline")


def run_full_pipeline(config_path: str = "configs/config.yaml"):
    logger.info("="*60)
    logger.info("STARTING FINSHIELD NETWORK TRAINING PIPELINE")
    logger.info("="*60)
    
    # Load configurations
    with open(config_path) as f:
        config = yaml.safe_load(f)
        
    data_config = config.get("data", {})
    
    # 1. Ingestion Pipeline
    ingestion = DataIngestionPipeline(
        raw_dir=data_config.get("raw_path", "data/raw"),
        processed_dir=data_config.get("processed_path", "data/processed")
    )
    
    # Check if raw data exists
    raw_file = Path(data_config.get("raw_path", "data/raw")) / "transactions.csv"
    if not raw_file.exists():
        logger.warning(f"Raw data file {raw_file} not found. Generating default mock logs...")
        ingestion.generate_synthetic_data(n_records=4000)
        
    df_raw = ingestion.run_pipeline("transactions.csv")
    
    # 2. Feature Generation
    logger.info("Engineering transactional features...")
    feature_gen = FeatureGenerator()
    feature_gen.fit(df_raw)
    df_engineered = feature_gen.generate_all_features(df_raw)
    
    # Define features
    exclude = ["transaction_id", "timestamp", "city", "country", "is_fraud"]
    feature_cols = [col for col in df_engineered.columns if col not in exclude]
    logger.info(f"Generated {len(feature_cols)} active training columns.")
    
    # 3. Data Preprocessing (Scaling / Categorical Encoding / Outliers Clamping)
    logger.info("Fitting and scaling feature matrix...")
    preprocessor = DataPreprocessor(models_dir=config.get("models", {}).get("save_path", "models"))
    df_transformed = preprocessor.fit_transform(df_engineered)
    preprocessor.save_artifacts()
    
    # Prepare features and target arrays
    X = df_transformed[feature_cols].fillna(0).values
    y = df_transformed["is_fraud"].values
    
    # Split training and test sets
    train_split = data_config.get("train_split", 0.7)
    split_idx = int(len(X) * train_split)
    
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    logger.info(f"Dataset split completed. Train: {len(X_train)} | Test: {len(X_test)}")
    
    # 4. Fit Baseline Models
    logger.info("Benchmarking machine learning estimators...")
    trainer = BaselineModelTrainer(
        config=config.get("models", {}),
        models_dir=config.get("models", {}).get("save_path", "models")
    )
    best_name, comparison = trainer.train_all(X_train, y_train, X_test, y_test)
    trainer.save_best_model()
    
    logger.info("="*60)
    logger.info("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    logger.info(f"Best Estimator: {best_name}")
    logger.info(f"Model weights saved to: {config.get('models', {}).get('save_path')}/{config.get('models', {}).get('best_model_name')}")
    logger.info("="*60)


if __name__ == "__main__":
    run_full_pipeline()
