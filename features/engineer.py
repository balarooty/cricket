"""Feature engineering pipeline."""

from typing import Dict, Any, List, Optional
import numpy as np
from features.schemas import (
    MatchInput,
    GroundFeatures,
    PlayerFeatures,
    FeatureVector,
)
from agents.ground_analyzer import GroundAnalyzer
from agents.player_analyzer import PlayerAnalyzer
from agents.match_analyzer import MatchAnalyzer
from loguru import logger


class FeatureEngineer:
    """Combines features from all agents and creates derived features."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize feature engineer.

        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        self.ground_analyzer = GroundAnalyzer(config)
        self.player_analyzer = PlayerAnalyzer(config)
        self.match_analyzer = MatchAnalyzer(config)

        self.rolling_windows = config.get("rolling_windows", [5, 10])

    def engineer_features(self, input_data: MatchInput) -> FeatureVector:
        """Engineer complete feature vector.

        Args:
            input_data: Match input data

        Returns:
            Complete feature vector
        """
        logger.info("Starting feature engineering")

        # Analyze components
        ground_features = self.ground_analyzer.analyze(input_data)
        player_features_dict = self.player_analyzer.analyze(input_data)
        match_features = self.match_analyzer.analyze(input_data)

        # Add derived features
        enhanced_player_features = self._add_derived_features(
            player_features_dict, ground_features
        )

        # Create interaction features
        interaction_features = self._create_interaction_features(
            enhanced_player_features, ground_features, match_features
        )

        feature_vector = FeatureVector(
            team1_features=enhanced_player_features["team1"],
            team2_features=enhanced_player_features["team2"],
            ground_features=ground_features,
            match_features={**match_features, **interaction_features},
        )

        logger.info("Feature engineering completed")
        return feature_vector

    def _add_derived_features(
        self,
        player_features_dict: Dict[str, List[PlayerFeatures]],
        ground_features: GroundFeatures,
    ) -> Dict[str, List[PlayerFeatures]]:
        """Add derived features based on ground conditions.

        Args:
            player_features_dict: Player features from analyzer
            ground_features: Ground features

        Returns:
            Enhanced player features
        """
        # Adjust player expectations based on pitch
        pitch_factor = self._get_pitch_adjustment_factor(ground_features)

        for team_key in ["team1", "team2"]:
            for player_feat in player_features_dict[team_key]:
                # Adjust strike rate expectation based on pitch
                player_feat.strike_rate = player_feat.strike_rate * pitch_factor

        return player_features_dict

    def _get_pitch_adjustment_factor(self, ground_features: GroundFeatures) -> float:
        """Get pitch adjustment factor for player expectations.

        Args:
            ground_features: Ground features

        Returns:
            Adjustment factor (1.0 = no change)
        """
        pitch_type = ground_features.pitch_type_encoded

        # Mapping: 0=bowling, 1=balanced, 2=batting, 3=spin, 4=pace
        factors = {0: 0.85, 1: 1.0, 2: 1.15, 3: 0.9, 4: 0.95}

        return factors.get(pitch_type, 1.0)

    def _create_interaction_features(
        self,
        player_features_dict: Dict[str, List[PlayerFeatures]],
        ground_features: GroundFeatures,
        match_features: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Create interaction features between components.

        Args:
            player_features_dict: Player features
            ground_features: Ground features
            match_features: Match features

        Returns:
            Interaction features
        """
        # Team strength calculations
        team1_strength = self.player_analyzer.calculate_team_strength(
            [None]  # type: ignore
        )  # Placeholder
        team2_strength = team1_strength  # Placeholder

        interaction = {
            "team1_avg_batting_avg": np.mean(
                [p.batting_avg for p in player_features_dict["team1"]]
            ),
            "team2_avg_batting_avg": np.mean(
                [p.batting_avg for p in player_features_dict["team2"]]
            ),
            "team1_avg_sr": np.mean(
                [p.strike_rate for p in player_features_dict["team1"]]
            ),
            "team2_avg_sr": np.mean(
                [p.strike_rate for p in player_features_dict["team2"]]
            ),
            "team1_avg_form": np.mean(
                [p.recent_form_avg for p in player_features_dict["team1"]]
            ),
            "team2_avg_form": np.mean(
                [p.recent_form_avg for p in player_features_dict["team2"]]
            ),
            "strength_diff": np.mean(
                [p.batting_avg for p in player_features_dict["team1"]]
            )
            - np.mean([p.batting_avg for p in player_features_dict["team2"]]),
            "ground_team1_interaction": (
                ground_features.venue_avg_runs
                * np.mean([p.batting_avg for p in player_features_dict["team1"]])
                / 100
            ),
            "ground_team2_interaction": (
                ground_features.venue_avg_runs
                * np.mean([p.batting_avg for p in player_features_dict["team2"]])
                / 100
            ),
        }

        return interaction

    def to_model_matrix(
        self, feature_vector: FeatureVector, target: str = "runs"
    ) -> np.ndarray:
        """Convert feature vector to model-ready matrix.

        Args:
            feature_vector: Feature vector
            target: Target variable (runs, boundaries, wickets, winner)

        Returns:
            Feature matrix for model input
        """
        features = []

        # Ground features (same for both teams)
        ground_feats = [
            feature_vector.ground_features.venue_avg_runs,
            feature_vector.ground_features.venue_avg_wickets,
            feature_vector.ground_features.venue_avg_fours,
            feature_vector.ground_features.venue_avg_sixes,
            feature_vector.ground_features.pitch_type_encoded,
            feature_vector.ground_features.ground_size_encoded,
            feature_vector.ground_features.is_day_night,
            feature_vector.ground_features.home_advantage,
        ]
        features.extend(ground_feats)

        # Team 1 aggregated features
        team1_feats = self._aggregate_team_features(
            feature_vector.team1_features
        )
        features.extend(team1_feats)

        # Team 2 aggregated features
        team2_feats = self._aggregate_team_features(
            feature_vector.team2_features
        )
        features.extend(team2_feats)

        # Match features
        match_feats = list(feature_vector.match_features.values())
        features.extend(match_feats)

        return np.array(features).reshape(1, -1)

    def _aggregate_team_features(
        self, player_features: List[PlayerFeatures]
    ) -> List[float]:
        """Aggregate player features to team level.

        Args:
            player_features: List of player features

        Returns:
            Aggregated team features
        """
        if not player_features:
            return [0.0] * 9

        aggs = [
            np.mean([p.batting_avg for p in player_features]),
            np.mean([p.strike_rate for p in player_features]),
            np.mean([p.recent_form_avg for p in player_features]),
            np.mean([p.venue_avg for p in player_features]),
            np.mean([p.vs_opponent_avg for p in player_features]),
            np.mean([p.boundary_rate for p in player_features]),
            np.sum([p.role_batsman for p in player_features]),
            np.sum([p.role_bowler for p in player_features]),
            np.sum([p.role_allrounder for p in player_features]),
        ]

        return aggs

    def get_feature_names(self) -> List[str]:
        """Get feature names for the model matrix.

        Returns:
            List of feature names
        """
        names = []

        # Ground features
        names.extend(
            [
                "venue_avg_runs",
                "venue_avg_wickets",
                "venue_avg_fours",
                "venue_avg_sixes",
                "pitch_type_encoded",
                "ground_size_encoded",
                "is_day_night",
                "home_advantage",
            ]
        )

        # Team 1 features
        names.extend(
            [
                "team1_avg_batting_avg",
                "team1_avg_sr",
                "team1_avg_form",
                "team1_venue_avg",
                "team1_vs_opp_avg",
                "team1_boundary_rate",
                "team1_batsmen_count",
                "team1_bowlers_count",
                "team1_allrounders_count",
            ]
        )

        # Team 2 features
        names.extend(
            [
                "team2_avg_batting_avg",
                "team2_avg_sr",
                "team2_avg_form",
                "team2_venue_avg",
                "team2_vs_opp_avg",
                "team2_boundary_rate",
                "team2_batsmen_count",
                "team2_bowlers_count",
                "team2_allrounders_count",
            ]
        )

        # Match features (dynamic, simplified here)
        names.extend(
            [
                "is_t20",
                "is_odi",
                "is_test",
                "is_day_night_match",
                "season",
                "tournament_importance",
                "toss_winner_team1",
                "toss_bat_first",
                "strength_diff",
                "ground_team1_interaction",
                "ground_team2_interaction",
            ]
        )

        return names
