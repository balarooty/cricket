"""Boundaries prediction models."""

from typing import Dict, Any
import numpy as np
import joblib
from pathlib import Path
from loguru import logger


class BoundariesPredictor:
    """Predicts total fours and sixes."""

    def __init__(self, model_dir: str = "data/models/boundaries"):
        """Initialize boundaries predictor.

        Args:
            model_dir: Directory to store/load models
        """
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)

        self.fours_model = None
        self.sixes_model = None

        self._load_models()

    def _load_models(self) -> None:
        """Load trained models."""
        fours_path = self.model_dir / "total_fours.pkl"
        sixes_path = self.model_dir / "total_sixes.pkl"

        if fours_path.exists():
            try:
                self.fours_model = joblib.load(fours_path)
                logger.info("Loaded fours model")
            except Exception as e:
                logger.warning(f"Could not load fours model: {e}")

        if sixes_path.exists():
            try:
                self.sixes_model = joblib.load(sixes_path)
                logger.info("Loaded sixes model")
            except Exception as e:
                logger.warning(f"Could not load sixes model: {e}")

    def predict_boundaries(
        self, features: np.ndarray, team1_name: str, team2_name: str
    ) -> Dict[str, Dict[str, float]]:
        """Predict fours and sixes for both teams.

        Args:
            features: Feature array
            team1_name: First team name
            team2_name: Second team name

        Returns:
            Dictionary with boundary predictions
        """
        predictions = {team1_name: {}, team2_name: {}}

        # Predict fours
        if self.fours_model:
            try:
                fours_pred1 = self.fours_model.predict(features)[0]
                fours_pred2 = self.fours_model.predict(features)[0]
                predictions[team1_name]["fours"] = max(0, int(round(float(fours_pred1))))
                predictions[team2_name]["fours"] = max(0, int(round(float(fours_pred2))))
            except Exception as e:
                logger.error(f"Error predicting fours: {e}")
                fours_heuristic = self._heuristic_fours(features)
                predictions[team1_name]["fours"] = fours_heuristic
                predictions[team2_name]["fours"] = fours_heuristic
        else:
            fours_heuristic = self._heuristic_fours(features)
            predictions[team1_name]["fours"] = fours_heuristic
            predictions[team2_name]["fours"] = fours_heuristic

        # Predict sixes
        if self.sixes_model:
            try:
                sixes_pred1 = self.sixes_model.predict(features)[0]
                sixes_pred2 = self.sixes_model.predict(features)[0]
                predictions[team1_name]["sixes"] = max(0, int(round(float(sixes_pred1))))
                predictions[team2_name]["sixes"] = max(0, int(round(float(sixes_pred2))))
            except Exception as e:
                logger.error(f"Error predicting sixes: {e}")
                sixes_heuristic = self._heuristic_sixes(features)
                predictions[team1_name]["sixes"] = sixes_heuristic
                predictions[team2_name]["sixes"] = sixes_heuristic
        else:
            sixes_heuristic = self._heuristic_sixes(features)
            predictions[team1_name]["sixes"] = sixes_heuristic
            predictions[team2_name]["sixes"] = sixes_heuristic

        return predictions

    def _heuristic_fours(self, features: np.ndarray) -> int:
        """Generate heuristic fours prediction.

        Args:
            features: Feature array

        Returns:
            Predicted fours
        """
        # Extract team boundary rate if available
        if features.shape[1] > 19:  # team1_boundary_rate position
            boundary_rate = features[0, 19]
        else:
            boundary_rate = 10.0

        # Estimate: boundary_rate * 20 overs / 100
        estimated = int((boundary_rate * 20) / 100)
        return max(10, min(30, estimated))

    def _heuristic_sixes(self, features: np.ndarray) -> int:
        """Generate heuristic sixes prediction.

        Args:
            features: Feature array

        Returns:
            Predicted sixes
        """
        # Extract pitch type
        if features.shape[1] > 4:
            pitch_type = features[0, 4]
        else:
            pitch_type = 1  # Balanced

        # Extract ground size
        if features.shape[1] > 5:
            ground_size = features[0, 5]
        else:
            ground_size = 1  # Medium

        # Adjust based on pitch and ground
        base = 8

        # Pitch adjustment
        if pitch_type == 2:  # Batting
            base += 3
        elif pitch_type == 0:  # Bowling
            base -= 2

        # Ground size adjustment (0=small, 1=medium, 2=large)
        base -= ground_size * 2

        return max(2, min(20, base))

    def train_fours(self, X: np.ndarray, y: np.ndarray) -> Any:
        """Train fours model.

        Args:
            X: Feature matrix
            y: Target values

        Returns:
            Trained model
        """
        from xgboost import XGBRegressor

        model = XGBRegressor(
            max_depth=5, learning_rate=0.1, n_estimators=150, random_state=42
        )
        model.fit(X, y)

        self.fours_model = model
        joblib.dump(model, self.model_dir / "total_fours.pkl")

        logger.info("Trained fours model")
        return model

    def train_sixes(self, X: np.ndarray, y: np.ndarray) -> Any:
        """Train sixes model.

        Args:
            X: Feature matrix
            y: Target values

        Returns:
            Trained model
        """
        from xgboost import XGBRegressor

        model = XGBRegressor(
            max_depth=5, learning_rate=0.1, n_estimators=150, random_state=42
        )
        model.fit(X, y)

        self.sixes_model = model
        joblib.dump(model, self.model_dir / "total_sixes.pkl")

        logger.info("Trained sixes model")
        return model
