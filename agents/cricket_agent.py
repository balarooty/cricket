"""Main cricket prediction agent orchestrator."""

from typing import Dict, Any, Optional
from datetime import datetime
import numpy as np
from loguru import logger

from features.schemas import (
    MatchInput,
    PredictionOutput,
    RunsAtOvers,
    Boundaries,
    BatsmenPrediction,
    MatchWinner,
)
from features.engineer import FeatureEngineer
from models.runs_predictor import RunsPredictor
from models.totals_predictor import TotalsPredictor
from models.boundaries_predictor import BoundariesPredictor
from models.winner_predictor import WinnerPredictor


class CricketPredictionAgent:
    """Main agent for cricket match predictions."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize cricket prediction agent.

        Args:
            config: Configuration dictionary
        """
        self.config = config or {}

        # Initialize components
        self.feature_engineer = FeatureEngineer(config)
        self.runs_predictor = RunsPredictor()
        self.totals_predictor = TotalsPredictor()
        self.boundaries_predictor = BoundariesPredictor()
        self.winner_predictor = WinnerPredictor()

        logger.info("CricketPredictionAgent initialized")

    def predict(self, input_data: MatchInput) -> PredictionOutput:
        """Generate complete match predictions.

        Args:
            input_data: Match input data

        Returns:
            Complete prediction output
        """
        logger.info(f"Starting prediction for {input_data.team1.name} vs {input_data.team2.name}")

        # Feature engineering
        feature_vector = self.feature_engineer.engineer_features(input_data)

        # Convert to model matrix
        features = self.feature_engineer.to_model_matrix(feature_vector)

        # Generate predictions
        team1_name = input_data.team1.name
        team2_name = input_data.team2.name

        # Runs at overs
        runs_at_overs = self._predict_runs_at_overs(features, team1_name, team2_name)

        # Total runs
        total_runs = self.totals_predictor.predict_total_runs(features, team1_name, team2_name)

        # Boundaries
        boundaries = self.boundaries_predictor.predict_boundaries(features, team1_name, team2_name)

        # Wickets
        wickets = self.totals_predictor.predict_wickets(features, team1_name, team2_name)

        # Batsmen predictions
        batsmen = self._predict_batsmen(input_data, feature_vector)

        # Match winner
        team1_strength = self._calculate_team_strength(feature_vector.team1_features)
        team2_strength = self._calculate_team_strength(feature_vector.team2_features)
        match_winner = self.winner_predictor.predict_winner(
            features, team1_name, team2_name, team1_strength, team2_strength
        )

        # Metadata
        model_metadata = {
            "model_version": "v1.0.0",
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "teams": [team1_name, team2_name],
            "venue": input_data.venue.name,
            "format": input_data.match_info.format.value,
        }

        output = PredictionOutput(
            runs_at_overs=runs_at_overs,
            total_runs=total_runs,
            boundaries=boundaries,
            wickets=wickets,
            batsmen=batsmen,
            match_winner=MatchWinner(**match_winner),
            model_metadata=model_metadata,
        )

        logger.info("Prediction completed successfully")
        return output

    def _predict_runs_at_overs(
        self, features: np.ndarray, team1_name: str, team2_name: str
    ) -> Dict[str, RunsAtOvers]:
        """Predict runs at different over intervals.

        Args:
            features: Feature array
            team1_name: First team name
            team2_name: Second team name

        Returns:
            Runs at overs predictions
        """
        # Predict for team1
        team1_preds = self.runs_predictor.predict(features, team1_name)

        # Predict for team2 (simplified - using same features)
        team2_preds = self.runs_predictor.predict(features, team2_name)

        # Format output
        team1_runs = RunsAtOvers(
            over_6=team1_preds[team1_name]["over_6"]["runs"],
            over_10=team1_preds[team1_name]["over_10"]["runs"],
            over_15=team1_preds[team1_name]["over_15"]["runs"],
            over_20=team1_preds[team1_name]["over_20"]["runs"],
        )

        team2_runs = RunsAtOvers(
            over_6=team2_preds[team2_name]["over_6"]["runs"],
            over_10=team2_preds[team2_name]["over_10"]["runs"],
            over_15=team2_preds[team2_name]["over_15"]["runs"],
            over_20=team2_preds[team2_name]["over_20"]["runs"],
        )

        return {team1_name: team1_runs, team2_name: team2_runs}

    def _predict_batsmen(
        self, input_data: MatchInput, feature_vector
    ) -> Dict[str, list[BatsmenPrediction]]:
        """Predict individual batsmen performance.

        Args:
            input_data: Match input data
            feature_vector: Feature vector

        Returns:
            Batsmen predictions for both teams
        """
        predictions = {input_data.team1.name: [], input_data.team2.name: []}

        # Predict for team1 batsmen
        for player in input_data.team1.players:
            if player.role.value in ["Batsman", "All-rounder", "Wicket-keeper"]:
                pred = self._predict_batsman(player, feature_vector.ground_features)
                predictions[input_data.team1.name].append(pred)

        # Predict for team2 batsmen
        for player in input_data.team2.players:
            if player.role.value in ["Batsman", "All-rounder", "Wicket-keeper"]:
                pred = self._predict_batsman(player, feature_vector.ground_features)
                predictions[input_data.team2.name].append(pred)

        return predictions

    def _predict_batsman(self, player, ground_features) -> BatsmenPrediction:
        """Predict individual batsman performance.

        Args:
            player: Player data
            ground_features: Ground features

        Returns:
            Batsman prediction
        """
        # Get player stats
        avg = player.stats.avg if player.stats.avg else 25
        sr = player.stats.sr if player.stats.sr else 120

        # Adjust based on pitch
        pitch_factor = 1.0
        if ground_features.pitch_type_encoded == 2:  # Batting pitch
            pitch_factor = 1.15
        elif ground_features.pitch_type_encoded == 0:  # Bowling pitch
            pitch_factor = 0.85

        # Predict runs (based on avg and pitch)
        predicted_runs = round(avg * pitch_factor)

        # Predict boundaries (based on rate and predicted runs)
        boundary_rate = 0.15  # Default 15% of runs from boundaries
        if player.stats.fours and player.stats.runs:
            boundary_rate = ((player.stats.fours * 4 + player.stats.sixes * 6) / player.stats.runs)

        predicted_fours = max(1, int((predicted_runs * boundary_rate) / 4))
        predicted_sixes = max(0, int((predicted_runs * boundary_rate * 0.3) / 6))

        return BatsmenPrediction(
            name=player.name,
            predicted_runs=predicted_runs,
            predicted_fours=predicted_fours,
            predicted_sixes=predicted_sixes,
            confidence=0.65,
        )

    def _calculate_team_strength(self, team_features) -> float:
        """Calculate overall team strength score.

        Args:
            team_features: List of player features

        Returns:
            Team strength score
        """
        if not team_features:
            return 50.0

        total_batting_avg = sum(p.batting_avg for p in team_features)
        total_sr = sum(p.strike_rate for p in team_features)
        total_form = sum(p.recent_form_avg for p in team_features)

        # Weighted score
        strength = (total_batting_avg * 2 + total_sr * 0.5 + total_form * 1.5) / len(team_features)

        return round(strength, 2)

    def batch_predict(self, input_data_list: list[MatchInput]) -> list[PredictionOutput]:
        """Generate predictions for multiple matches.

        Args:
            input_data_list: List of match input data

        Returns:
            List of prediction outputs
        """
        results = []
        for input_data in input_data_list:
            try:
                result = self.predict(input_data)
                results.append(result)
            except Exception as e:
                logger.error(f"Error predicting match: {e}")
                continue

        return results

    def get_feature_importance(self, model_name: str) -> Dict[str, float]:
        """Get feature importance for a model.

        Args:
            model_name: Name of the model

        Returns:
            Feature importance dictionary
        """
        # This would return feature importance from trained models
        # Placeholder for now
        return {}

    def update_config(self, **kwargs) -> None:
        """Update agent configuration.

        Args:
            **kwargs: Configuration key-value pairs
        """
        self.config.update(kwargs)
