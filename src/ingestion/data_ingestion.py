import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional
from datetime import datetime, timedelta

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger("DataIngestion")


class SchemaValidator:
    """Validates the transaction dataframe against standard schemas."""
    
    EXPECTED_SCHEMA = {
        "transaction_id": "object",
        "user_id": "int64",
        "merchant_id": "int64",
        "amount": "float64",
        "timestamp": "datetime64[ns]",
        "city": "object",
        "country": "object",
        "device_id": "object",
        "browser": "object",
        "ip_address": "object",
        "transaction_type": "object"
    }

    @classmethod
    def validate(cls, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        """Validates columns and basic datatypes. Returns (is_valid, errors)."""
        errors = []
        for col, expected_dtype in cls.EXPECTED_SCHEMA.items():
            if col not in df.columns:
                errors.append(f"Missing column: {col}")
                continue
            
            # Timestamp handling
            if expected_dtype.startswith("datetime"):
                if not pd.api.types.is_datetime64_any_dtype(df[col]):
                    errors.append(f"Column '{col}' must be a datetime. Got {df[col].dtype}")
            # Integer checking
            elif expected_dtype.startswith("int"):
                if not pd.api.types.is_integer_dtype(df[col]):
                    errors.append(f"Column '{col}' must be integer. Got {df[col].dtype}")
            # Float checking
            elif expected_dtype.startswith("float"):
                if not pd.api.types.is_float_dtype(df[col]):
                    errors.append(f"Column '{col}' must be float. Got {df[col].dtype}")
            
        return len(errors) == 0, errors


class DataIngestionPipeline:
    """Manages raw transactional data ingestion, cleaning and validation."""
    
    def __init__(self, raw_dir: str = "data/raw", processed_dir: str = "data/processed"):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def load_raw_csv(self, filename: str) -> pd.DataFrame:
        """Loads a CSV transaction log file, handling parse exceptions."""
        filepath = self.raw_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Raw data file not found: {filepath}")
            
        logger.info(f"Loading raw transactions from {filepath}")
        try:
            df = pd.read_csv(filepath)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            return df
        except Exception as e:
            logger.error(f"Error parsing raw CSV file {filepath}: {e}")
            raise

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cleans duplicate transactions and handles missing values."""
        initial_rows = len(df)
        
        # Remove duplicates
        df = df.drop_duplicates(subset=["transaction_id"])
        dup_removed = initial_rows - len(df)
        if dup_removed > 0:
            logger.info(f"Removed {dup_removed} duplicate transaction records.")
            
        # Impute missing values
        # Amount: fill with median
        if df["amount"].isnull().any():
            median_amt = df["amount"].median()
            df["amount"] = df["amount"].fillna(median_amt)
            logger.info("Imputed missing amounts with median value.")
            
        # Browser/Device/IP: fill with unknown markers
        categorical_cols = ["browser", "device_id", "ip_address", "city", "country", "transaction_type"]
        for col in categorical_cols:
            if col in df.columns and df[col].isnull().any():
                df[col] = df[col].fillna("UNKNOWN")
                logger.info(f"Imputed missing categorical '{col}' with 'UNKNOWN'.")
                
        return df

    def run_pipeline(self, filename: str) -> pd.DataFrame:
        """Executes ingestion, validation, cleanup, and storage tasks."""
        try:
            df = self.load_raw_csv(filename)
            
            # Validate schema
            is_valid, errors = SchemaValidator.validate(df)
            if not is_valid:
                logger.error(f"Schema validation failed: {errors}")
                raise ValueError(f"Invalid dataset schema: {errors}")
                
            # Clean data
            df_cleaned = self.clean_data(df)
            
            # Save processed dataset
            output_path = self.processed_dir / "processed_transactions.csv"
            df_cleaned.to_csv(output_path, index=False)
            logger.info(f"Successfully processed {len(df_cleaned)} rows and saved to {output_path}")
            
            return df_cleaned
        except Exception as e:
            logger.error(f"Data ingestion pipeline execution failed: {e}")
            raise

    def generate_synthetic_data(self, filename: str = "transactions.csv", n_records: int = 5000, fraud_ratio: float = 0.03) -> None:
        """Generates realistic transaction logs with fraud triggers for system training."""
        logger.info(f"Generating {n_records} synthetic transaction entries with {fraud_ratio*100}% fraud ratio.")
        
        np.random.seed(42)
        
        users = [1000 + i for i in range(100)]
        merchants = [5000 + i for i in range(20)]
        devices = [f"DEV_{100 + i}" for i in range(80)]
        browsers = ["Chrome", "Safari", "Firefox", "Edge"]
        types = ["purchase", "transfer", "withdrawal", "payment"]
        
        # Geolocation tuples (City, Country)
        locations = [
            ("Delhi", "India"),
            ("London", "United Kingdom"),
            ("New York", "United States"),
            ("Tokyo", "Japan"),
            ("Paris", "France"),
            ("Sydney", "Australia")
        ]
        
        # Base templates
        records = []
        base_time = datetime.now() - timedelta(days=30)
        
        # Seed profiles for preset users to guarantee perfect test cases matching app.js
        user_home_location = {}
        user_primary_device = {}
        
        # User 1002 (Typical): home London, device DEV_102
        user_home_location[1002] = ("London", "United Kingdom")
        user_primary_device[1002] = "DEV_102"
        
        # User 1010 (Travel/Suspicious): home London, device DEV_102
        user_home_location[1010] = ("London", "United Kingdom")
        user_primary_device[1010] = "DEV_102"
        
        # User 1045 (Risk/High Risk): home London, device DEV_102
        user_home_location[1045] = ("London", "United Kingdom")
        user_primary_device[1045] = "DEV_102"
        
        for u in users:
            if u not in user_home_location:
                loc_idx = np.random.randint(len(locations))
                user_home_location[u] = locations[loc_idx]
            if u not in user_primary_device:
                user_primary_device[u] = np.random.choice(devices)
        
        for i in range(n_records):
            tx_id = f"TXN_{100000 + i}"
            u_id = int(np.random.choice(users))
            m_id = int(np.random.choice(merchants))
            
            # 95% chance of home location, else random location
            if np.random.random() < 0.95:
                city, country = user_home_location[u_id]
            else:
                loc_idx = np.random.randint(len(locations))
                city, country = locations[loc_idx]
                
            # 90% chance of primary device, else random device
            if np.random.random() < 0.90:
                dev = user_primary_device[u_id]
            else:
                dev = np.random.choice(devices)
                
            browser = np.random.choice(browsers)
            ip = f"192.168.1.{np.random.randint(1, 254)}"
            txtype = np.random.choice(types)
            
            # Log time increment (random time spread over 30 days)
            time_delta = timedelta(seconds=int(np.random.randint(0, 30 * 24 * 3600)))
            timestamp = base_time + time_delta
            
            # Normal amount (log-normal distribution)
            amount = float(round(np.random.lognormal(mean=3.8, sigma=0.4), 2))
            
            is_fraud = 0
            
            records.append({
                "transaction_id": tx_id,
                "user_id": u_id,
                "merchant_id": m_id,
                "amount": amount,
                "timestamp": timestamp,
                "city": city,
                "country": country,
                "device_id": dev,
                "browser": browser,
                "ip_address": ip,
                "transaction_type": txtype,
                "is_fraud": is_fraud
            })
            
        df = pd.DataFrame(records)
        df = df.sort_values(by="timestamp").reset_index(drop=True)
        
        # Inject deliberate fraud scenarios
        # Scenario A: High amount outliers
        n_fraud = int(n_records * fraud_ratio)
        fraud_indices = np.random.choice(df.index, n_fraud, replace=False)
        df.loc[fraud_indices, "is_fraud"] = 1
        df.loc[fraud_indices, "amount"] = np.random.uniform(2000, 9000)
        
        # Scenario B: Night transaction frauds
        night_indices = df[(df["timestamp"].dt.hour >= 1) & (df["timestamp"].dt.hour <= 4) & (df["is_fraud"] == 0)].index
        n_night_frauds = min(len(night_indices), int(n_fraud * 0.25))
        if n_night_frauds > 0:
            chosen_night = np.random.choice(night_indices, n_night_frauds, replace=False)
            df.loc[chosen_night, "is_fraud"] = 1
            df.loc[chosen_night, "amount"] = np.random.uniform(1500, 6000)
            
        # Scenario C: Geolocation travel jump anomalies
        # We inject duplicate user IDs with short time difference but vastly different cities
        # to trigger impossible travel
        for i in range(10):
            idx = np.random.randint(100, n_records - 100)
            u_id = df.loc[idx, "user_id"]
            orig_time = df.loc[idx, "timestamp"]
            
            # Create a transaction for same user 15 minutes later in London, when original was Delhi
            df.loc[idx + 1, "user_id"] = u_id
            df.loc[idx + 1, "timestamp"] = orig_time + timedelta(minutes=15)
            df.loc[idx + 1, "city"] = "London"
            df.loc[idx + 1, "country"] = "United Kingdom"
            df.loc[idx + 1, "amount"] = np.random.uniform(1800, 5500)
            df.loc[idx + 1, "is_fraud"] = 1
            
        # Scenario D: Unrecognized Device spamming
        # A single user changing devices rapidly
        for i in range(5):
            idx = np.random.randint(10, n_records - 50)
            u_id = df.loc[idx, "user_id"]
            # Trigger 3 quick transactions with different devices
            for j in range(3):
                df.loc[idx + j, "user_id"] = u_id
                df.loc[idx + j, "device_id"] = f"NEW_DEV_{np.random.randint(999, 9999)}"
                df.loc[idx + j, "amount"] = np.random.uniform(1200, 4500)
                df.loc[idx + j, "is_fraud"] = 1
                
        # Save raw csv
        output_filepath = self.raw_dir / filename
        df.to_csv(output_filepath, index=False)
        logger.info(f"Successfully generated and wrote raw data to {output_filepath}")
