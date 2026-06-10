import logging
from typing import Dict, Any

logger = logging.getLogger("RiskScoring")


class RiskScoringEngine:
    """Computes fraud risk score metrics and maps probabilities to risk levels (LOW, MEDIUM, HIGH)."""
    
    def __init__(self, low_threshold: int = 30, medium_threshold: int = 70):
        self.low_threshold = low_threshold
        self.medium_threshold = medium_threshold

    def calculate_risk(self, probability: float) -> Dict[str, Any]:
        """Converts raw float probability into risk score (0-100) and risk level classification."""
        try:
            # Clip and scale probability
            clamped_prob = max(0.0, min(1.0, probability))
            risk_score = int(round(clamped_prob * 100))
            
            # Classify level
            if risk_score <= self.low_threshold:
                risk_level = "LOW"
            elif risk_score <= self.medium_threshold:
                risk_level = "MEDIUM"
            else:
                risk_level = "HIGH"
                
            logger.info(f"Risk Evaluation -> Prob: {probability:.4f} | Score: {risk_score} | Level: {risk_level}")
            
            return {
                "risk_score": risk_score,
                "risk_level": risk_level
            }
        except Exception as e:
            logger.error(f"Error calculating risk: {e}")
            raise
