"""Total runs and wickets prediction models."""

from typing import Dict, Any, Optional
import numpy as np
import joblib
from pathlib import Path
from loguru import logger


class TotalsPredictor:
    """Predicts total runs and wickets."""

    def __init__(self, model_dir: str = "data/models"):
        """Initialize totals predictor.

        Args:
            model_dir: Directory to store/load models
        """
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)

        self.total_runs_model = None
        self.wickets_model = None

        self._load_models()

    def _load_models(self) -> None:
        """Load trained models."""
        runs_path = self.model_dir / "total_runs.pkl"
        wickets_path = self.model_dir / "total_wickets.pkl"

        if runs_path.exists():
            try:
                self.total_runs_model = joblib.load(runs_path)
                logger.info("Loaded total runs model")
            except Exception as e:
                logger.warning(f"Could not load total runs model: {e}")

        if wickets_path.exists():
            try:
                self.wickets_model = joblib.load(wickets_path)
                logger.info("Loaded wickets model")
            except Exception as e:
                logger.warning(f"Could not load wickets model: {e}")

    def predict_total_runs(
        self, features: np.ndarray, team1_name: str, team2_name: str
    ) -> Dict[str, float]:
        """Predict total runs for both teams.

        Args:
            features: Feature array
            team1_name: First team name
            team2_name: Second team name

        Returns:
            Dictionary with total runs predictions
        """
        predictions = {}

        if self.total_runs_model:
            try:
                # Predict for team1
                pred1 = self.total_runs_model.predict(features)[0]
                predictions[team1_name] = max(0, round(float(pred1), 2))

                # Predict for team2 (same features, could be enhanced)
                pred2 = self.total_runs_model.predict(features)[0]
                predictions[team2_name] = max(0, round(float(pred2), 2))

                return predictions
            except Exception as e:
                logger.error(f"Error predicting total runs: {e}")

        # Fallback heuristic
        return self._heuristic_total_runs(features, team1_name, team2_name)

    def predict_wickets(
        self, features: np.ndarray, team1_name: str, team2_name: str
    ) -> Dict[str, float]:
        """Predict total wickets for both teams.

        Args:
            features: Feature array
            team1_name: First team name
            team2_name: Second team name

        Returns:
            Dictionary with wickets predictions
        """
        predictions = {}

        if self.wickets_model:
            try:
                pred1 = self.wickets_model.predict(features)[0]
                predictions[team1_name] = max(0, min(10, int(round(float(pred1)))))

                pred2 = self.wickets_model.predict(features)[0]
                predictions[team2_name] = max(0, min(10, int(round(float(pred2)))))

                return predictions
            except Exception as e:
                logger.error(f"Error predicting wickets: {e}")

        # Fallback heuristic
        return self._heuristic_wickets(features, team1_name, team2_name)

    def _heuristic_total_runs(
        self, features: np.ndarray, team1_name: str, team2_name: str
    ) -> Dict[str, float]:
        """Generate heuristic total runs prediction.

        Args:
            features: Feature array
            team1_name: First team name
            team2_name: Second team name

        Returns:
            Total runs predictions
        """
        # Extract venue avg runs
        if features.shape[1] > 0:
            venue_avg = features[0, 0]
        else:
            venue_avg = 160

        # Default predictions
        predictions = {
            team1_name: round(venue_avg * 0.98, 2),
            team2_name: round(venue_avg * 0.95, 2),
        }

        return predictions

    def _heuristic_wickets(
        self, features: np.ndarray, team1_name: str, team2_name: str
    ) -> Dict[str, float]:
        """Generate heuristic wickets prediction.

        Args:
            features: Feature array
            team1_name: First team name
            team2_name: Second team name

        Returns:
            Wickets predictions
        """
        # Extract pitch type
        if features.shape[1] > 4:
            pitch_type = features[0, 4]
        else:
            pitch_type = 1  # Balanced

        # Pitch type: 0=bowling, 1=balanced, 2=batting
        wickets_map = {0: 7.5, 1: 6.0, 2: 4.5}

        base_wickets = wickets_map.get(pitch_type, 6.0)

        return {
            team1_name: round(base_wickets),
            team2_name: round(base_wickets),
        }

    def train_total_runs(self, X: np.ndarray, y: np.ndarray) -> Any:
        """Train total runs model.

        Args:
            X: Feature matrix
            y: Target values

        Returns:
            Trained model
        """
        from xgboost import XGBRegressor

        model = XGBRegressor(
            max_depth=7, learning_rate=0.05, n_estimators=300, random_state=42
        )
        model.fit(X, y)

        self.total_runs_model = model
        joblib.dump(model, self.model_dir / "total_runs.pkl")

        logger.info("Trained total runs model")
        return model

    def train_wickets(self, X: np.ndarray, y: np.ndarray) -> Any:
        """Train wickets model.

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

        self.wickets_model = model
        joblib.dump(model, self.model_dir / "total_wickets.pkl")

        logger.info("Trained wickets model")
        return model
