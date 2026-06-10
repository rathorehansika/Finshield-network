import logging
from typing import Dict, Any, List, Tuple, Optional
import numpy as np

logger = logging.getLogger("BehaviorAnalysis")


class UserBehaviorProfiler:
    """Stores user behavioral baselines and flags anomalous transactional deviations."""
    
    def __init__(self, spending_multiplier: float = 5.0, min_history_records: int = 3):
        self.spending_multiplier = spending_multiplier
        self.min_history_records = min_history_records
        # User profiles memory: user_id -> baseline details
        self.profiles: Dict[int, Dict[str, Any]] = {}

    def fit_profiles(self, df: Any) -> "UserBehaviorProfiler":
        """Builds profile dicts from a historical Pandas DataFrame."""
        logger.info("Fitting user behavior profiles from historical logs...")
        
        # Group by user
        for uid, group in df.groupby("user_id"):
            amounts = group["amount"].values
            cities = group["city"].astype(str).str.upper().values
            devices = group["device_id"].astype(str).str.upper().values
            timestamps = group["timestamp"]
            hours = timestamps.dt.hour.values
            
            avg_spend = float(np.mean(amounts))
            std_spend = float(np.std(amounts)) if len(amounts) > 1 else 0.0
            
            # Usual values (top occurrences)
            usual_cities = list(group["city"].astype(str).str.upper().value_counts().index[:3])
            usual_devices = list(group["device_id"].astype(str).str.upper().value_counts().index[:3])
            usual_hours = list(group["timestamp"].dt.hour.value_counts().index[:4])
            
            # Spend range: [10th percentile, 90th percentile]
            spend_min = float(np.percentile(amounts, 10))
            spend_max = float(np.percentile(amounts, 90))
            
            self.profiles[uid] = {
                "avg_spend": avg_spend,
                "std_spend": std_spend,
                "usual_cities": usual_cities,
                "usual_devices": usual_devices,
                "usual_hours": usual_hours,
                "spend_range": (spend_min, spend_max),
                "history_count": len(group)
            }
            
        logger.info(f"Fitted behavior profiles for {len(self.profiles)} users.")
        return self

    def analyze_transaction(self, user_id: int, amount: float, city: str, device_id: str, hour: int) -> Dict[str, Any]:
        """Compares current transaction features with cached profile to detect fraud triggers."""
        try:
            profile = self.profiles.get(user_id)
            if not profile or profile["history_count"] < self.min_history_records:
                return {
                    "behavior_anomaly": False,
                    "reason": "Insufficent historical data to profile user."
                }
                
            city_upper = str(city).upper()
            device_upper = str(device_id).upper()
            
            reasons = []
            
            # 1. Amount multiplier check
            avg_spend = profile["avg_spend"]
            if amount > avg_spend * self.spending_multiplier:
                multiple = amount / (avg_spend + 1e-5)
                reasons.append(f"Transaction amount ({amount:.2f}) is {multiple:.1f}x above normal spending average ({avg_spend:.2f})")
                
            # 2. Location check
            if city_upper not in profile["usual_cities"]:
                reasons.append(f"Unusual city location: {city}. User typically transacts in {', '.join(profile['usual_cities'])}")
                
            # 3. Device check
            if device_upper not in profile["usual_devices"]:
                reasons.append(f"New device detected: {device_id}. User typically uses {', '.join(profile['usual_devices'])}")
                
            # 4. Hour check
            if hour not in profile["usual_hours"]:
                reasons.append(f"Unusual time of day: hour {hour}. Standard hours: {', '.join(map(str, profile['usual_hours']))}")
                
            is_anomaly = len(reasons) > 0
            
            return {
                "behavior_anomaly": is_anomaly,
                "reason": "; ".join(reasons) if is_anomaly else "Transaction complies with user historical behavior profile."
            }
            
        except Exception as e:
            logger.error(f"Error executing user behavior analysis: {e}")
            raise
