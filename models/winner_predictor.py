"""Match winner prediction model."""

from typing import Dict, Any, Optional
import numpy as np
import joblib
from pathlib import Path
from loguru import logger


class WinnerPredictor:
    """Predicts match winner."""

    def __init__(self, model_dir: str = "data/models/winner"):
        """Initialize winner predictor.

        Args:
            model_dir: Directory to store/load models
        """
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)

        self.model = None
        self._load_model()

    def _load_model(self) -> None:
        """Load trained model."""
        model_path = self.model_dir / "match_winner.pkl"

        if model_path.exists():
            try:
                self.model = joblib.load(model_path)
                logger.info("Loaded winner prediction model")
            except Exception as e:
                logger.warning(f"Could not load winner model: {e}")

    def predict_winner(
        self,
        features: np.ndarray,
        team1_name: str,
        team2_name: str,
        team1_strength: float,
        team2_strength: float,
    ) -> Dict[str, Any]:
        """Predict match winner.

        Args:
            features: Feature array
            team1_name: First team name
            team2_name: Second team name
            team1_strength: Team 1 strength score
            team2_strength: Team 2 strength score

        Returns:
            Winner prediction with confidence
        """
        if self.model:
            try:
                # Get probability of team1 winning
                proba = self.model.predict_proba(features)[0]

                if len(proba) >= 2:
                    team1_prob = float(proba[1])
                    team2_prob = float(proba[0])

                    if team1_prob > team2_prob:
                        return {
                            "team": team1_name,
                            "confidence": round(team1_prob, 3),
                            "team1_probability": round(team1_prob, 3),
                            "team2_probability": round(team2_prob, 3),
                        }
                    else:
                        return {
                            "team": team2_name,
                            "confidence": round(team2_prob, 3),
                            "team1_probability": round(team1_prob, 3),
                            "team2_probability": round(team2_prob, 3),
                        }
            except Exception as e:
                logger.error(f"Error predicting winner: {e}")

        # Fallback to heuristic
        return self._heuristic_winner(
            team1_name, team2_name, team1_strength, team2_strength
        )

    def _heuristic_winner(
        self,
        team1_name: str,
        team2_name: str,
        team1_strength: float,
        team2_strength: float,
    ) -> Dict[str, Any]:
        """Generate heuristic winner prediction.

        Args:
            team1_name: First team name
            team2_name: Second team name
            team1_strength: Team 1 strength
            team2_strength: Team 2 strength

        Returns:
            Winner prediction
        """
        total = team1_strength + team2_strength
        team1_prob = team1_strength / total if total > 0 else 0.5
        team2_prob = team2_strength / total if total > 0 else 0.5

        if team1_prob > team2_prob:
            return {
                "team": team1_name,
                "confidence": round(team1_prob, 3),
                "team1_probability": round(team1_prob, 3),
                "team2_probability": round(team2_prob, 3),
                "method": "heuristic",
            }
        else:
            return {
                "team": team2_name,
                "confidence": round(team2_prob, 3),
                "team1_probability": round(team1_prob, 3),
                "team2_probability": round(team2_prob, 3),
                "method": "heuristic",
            }

    def train(self, X: np.ndarray, y: np.ndarray) -> Any:
        """Train winner prediction model.

        Args:
            X: Feature matrix
            y: Target labels (0 or 1)

        Returns:
            Trained model
        """
        from xgboost import XGBClassifier

        model = XGBClassifier(
            max_depth=6,
            learning_rate=0.05,
            n_estimators=200,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
        )
        model.fit(X, y)

        self.model = model
        joblib.dump(model, self.model_dir / "match_winner.pkl")

        logger.info("Trained winner prediction model")
        return model
