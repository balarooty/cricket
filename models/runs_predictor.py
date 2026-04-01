"""Runs prediction models."""

from typing import Dict, Any, Optional, List
import numpy as np
import joblib
from pathlib import Path
from loguru import logger


class RunsPredictor:
    """Predicts runs at different over intervals."""

    def __init__(self, model_dir: str = "data/models/runs"):
        """Initialize runs predictor.

        Args:
            model_dir: Directory to store/load models
        """
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)

        self.models = {}
        self.over_intervals = [6, 10, 15, 20]

        self._load_models()

    def _load_models(self) -> None:
        """Load trained models."""
        for over in self.over_intervals:
            model_path = self.model_dir / f"runs_over_{over}.pkl"
            if model_path.exists():
                try:
                    self.models[over] = joblib.load(model_path)
                    logger.info(f"Loaded model for {over} overs")
                except Exception as e:
                    logger.warning(f"Could not load model for {over} overs: {e}")
            else:
                logger.warning(f"No model found for {over} overs at {model_path}")

    def predict(
        self, features: np.ndarray, team_name: str
    ) -> Dict[str, Dict[str, float]]:
        """Predict runs at different over intervals.

        Args:
            features: Feature array
            team_name: Name of the team

        Returns:
            Dictionary with predictions for each over interval
        """
        predictions = {}

        for over in self.over_intervals:
            if over in self.models:
                try:
                    pred = self.models[over].predict(features)[0]
                    predictions[f"over_{over}"] = {
                        "runs": max(0, round(float(pred), 2)),
                        "confidence": 0.75,  # Placeholder
                    }
                except Exception as e:
                    logger.error(f"Error predicting for {over} overs: {e}")
                    # Use heuristic fallback
                    predictions[f"over_{over}"] = self._heuristic_prediction(
                        over, features
                    )
            else:
                # No trained model, use heuristic
                predictions[f"over_{over}"] = self._heuristic_prediction(over, features)

        return {team_name: predictions}

    def _heuristic_prediction(
        self, over: int, features: np.ndarray
    ) -> Dict[str, float]:
        """Generate heuristic prediction when model unavailable.

        Args:
            over: Over interval
            features: Feature array

        Returns:
            Prediction dictionary
        """
        # Extract relevant features (heuristic positions)
        if features.shape[1] > 8:  # venue_avg_runs at position 0 for team
            venue_avg = features[0, 8] if features.shape[1] > 8 else 160
        else:
            venue_avg = 160

        if features.shape[1] > 9:  # team batting avg
            team_batting_avg = features[0, 9] if features.shape[1] > 9 else 30
        else:
            team_batting_avg = 30

        # Simple heuristic
        base_runs = (venue_avg / 20) * over
        adjustment = (team_batting_avg / 30) * base_runs * 0.2

        predicted_runs = base_runs + adjustment

        return {"runs": round(float(predicted_runs), 2), "confidence": 0.5}

    def train(
        self, X: np.ndarray, y_dict: Dict[int, np.ndarray]
    ) -> Dict[int, Any]:
        """Train models for all over intervals.

        Args:
            X: Feature matrix
            y_dict: Dictionary mapping over to target values

        Returns:
            Dictionary of trained models
        """
        from xgboost import XGBRegressor

        trained = {}

        for over, y in y_dict.items():
            try:
                model = XGBRegressor(
                    max_depth=6,
                    learning_rate=0.1,
                    n_estimators=200,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                )
                model.fit(X, y)
                self.models[over] = model

                # Save model
                model_path = self.model_dir / f"runs_over_{over}.pkl"
                joblib.dump(model, model_path)

                trained[over] = model
                logger.info(f"Trained model for {over} overs")
            except Exception as e:
                logger.error(f"Error training model for {over} overs: {e}")

        return trained
