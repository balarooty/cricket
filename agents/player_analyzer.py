"""Player performance analysis agent."""

from typing import Dict, Any, Optional, List
from features.schemas import (
    MatchInput,
    PlayerFeatures,
    Player,
    PlayerRole,
)
from agents.base import BaseAgent
import numpy as np


class PlayerAnalyzer(BaseAgent):
    """Analyzes player performance and form."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize player analyzer.

        Args:
            config: Agent configuration
        """
        super().__init__(config)
        self.form_matches = config.get("form_matches", 5) if config else 5

    def analyze(self, input_data: MatchInput) -> Dict[str, List[PlayerFeatures]]:
        """Analyze all players in the match.

        Args:
            input_data: Match input data

        Returns:
            Dictionary with team1 and team2 player features
        """
        team1_features = [
            self._analyze_player(player, input_data) for player in input_data.team1.players
        ]
        team2_features = [
            self._analyze_player(player, input_data) for player in input_data.team2.players
        ]

        return {"team1": team1_features, "team2": team2_features}

    def _analyze_player(
        self, player: Player, input_data: MatchInput
    ) -> PlayerFeatures:
        """Analyze individual player.

        Args:
            player: Player data
            input_data: Match input data

        Returns:
            Player features
        """
        stats = player.stats

        # Basic statistics
        batting_avg = self._get_batting_avg(stats)
        strike_rate = self._get_strike_rate(stats)
        recent_form_avg = self._calculate_recent_form(player)
        venue_avg = self._get_venue_avg(player)
        vs_opponent_avg = self._get_vs_opponent_avg(player)
        boundary_rate = self._calculate_boundary_rate(stats)

        # Encode role
        role_batsman, role_bowler, role_allrounder, role_wicketkeeper = (
            self._encode_role(player.role)
        )

        return PlayerFeatures(
            batting_avg=batting_avg,
            strike_rate=strike_rate,
            recent_form_avg=recent_form_avg,
            venue_avg=venue_avg,
            vs_opponent_avg=vs_opponent_avg,
            boundary_rate=boundary_rate,
            role_batsman=role_batsman,
            role_bowler=role_bowler,
            role_allrounder=role_allrounder,
            role_wicketkeeper=role_wicketkeeper,
        )

    def _get_batting_avg(self, stats) -> float:
        """Get batting average.

        Args:
            stats: Player statistics

        Returns:
            Batting average (default 25)
        """
        if stats.avg and stats.avg > 0:
            return stats.avg
        # Calculate from runs and innings if not provided
        if stats.runs > 0 and stats.innings and stats.innings > 0:
            not_outs = stats.not_outs or 0
            return round(stats.runs / (stats.innings - not_outs), 2)
        return 25.0  # Default average

    def _get_strike_rate(self, stats) -> float:
        """Get strike rate.

        Args:
            stats: Player statistics

        Returns:
            Strike rate (default 120)
        """
        if stats.sr and stats.sr > 0:
            return stats.sr
        # Calculate if not provided
        if stats.runs > 0 and stats.balls_faced and stats.balls_faced > 0:
            return round((stats.runs / stats.balls_faced) * 100, 2)
        return 120.0  # Default strike rate for T20

    def _calculate_recent_form(self, player: Player) -> float:
        """Calculate recent form average.

        Args:
            player: Player data

        Returns:
            Recent form average (runs per match)
        """
        if player.recent_form and len(player.recent_form) > 0:
            return round(np.mean(player.recent_form), 2)
        # Use batting avg as fallback
        return self._get_batting_avg(player.stats)

    def _get_venue_avg(self, player: Player) -> float:
        """Get player average at venue.

        Args:
            player: Player data

        Returns:
            Venue average (falls back to batting avg)
        """
        if player.venue_avg and player.venue_avg > 0:
            return player.venue_avg
        return self._get_batting_avg(player.stats)

    def _get_vs_opponent_avg(self, player: Player) -> float:
        """Get player average against opponent.

        Args:
            player: Player data

        Returns:
            Average vs opponent (falls back to batting avg)
        """
        if player.vs_opponent_avg and player.vs_opponent_avg > 0:
            return player.vs_opponent_avg
        return self._get_batting_avg(player.stats)

    def _calculate_boundary_rate(self, stats) -> float:
        """Calculate boundary rate (boundaries per 100 balls).

        Args:
            stats: Player statistics

        Returns:
            Boundary rate
        """
        total_boundaries = (stats.fours or 0) + (stats.sixes or 0)
        if stats.balls_faced and stats.balls_faced > 0:
            return round((total_boundaries / stats.balls_faced) * 100, 2)
        # Estimate from runs if balls not available
        if stats.runs > 0 and stats.innings and stats.innings > 0:
            # Rough estimate
            return round((total_boundaries / (stats.innings * 20)) * 100, 2)
        return 10.0  # Default boundary rate

    def _encode_role(self, role: PlayerRole) -> tuple:
        """One-hot encode player role.

        Args:
            role: Player role enum

        Returns:
            Tuple of (batsman, bowler, allrounder, wicketkeeper)
        """
        role_mapping = {
            PlayerRole.BATSMAN: (1, 0, 0, 0),
            PlayerRole.BOWLER: (0, 1, 0, 0),
            PlayerRole.ALL_ROUNDER: (0, 0, 1, 0),
            PlayerRole.WICKET_KEEPER: (0, 0, 0, 1),
        }
        return role_mapping.get(role, (0, 0, 1, 0))  # Default all-rounder

    def calculate_team_strength(self, players: List[Player]) -> Dict[str, float]:
        """Calculate overall team strength metrics.

        Args:
            players: List of players

        Returns:
            Team strength metrics
        """
        features = [self._analyze_player(p, None) for p in players]  # type: ignore

        top_order = features[:3] if len(features) >= 3 else features
        middle_order = features[3:6] if len(features) >= 6 else features[3:]

        avg_batting_avg = np.mean([f.batting_avg for f in features])
        avg_strike_rate = np.mean([f.strike_rate for f in features])
        avg_form = np.mean([f.recent_form_avg for f in features])
        avg_boundary_rate = np.mean([f.boundary_rate for f in features])

        top_order_avg = (
            np.mean([f.batting_avg for f in top_order]) if top_order else avg_batting_avg
        )
        middle_order_avg = (
            np.mean([f.batting_avg for f in middle_order])
            if middle_order
            else avg_batting_avg
        )

        return {
            "avg_batting_avg": avg_batting_avg,
            "avg_strike_rate": avg_strike_rate,
            "avg_form": avg_form,
            "avg_boundary_rate": avg_boundary_rate,
            "top_order_strength": top_order_avg,
            "middle_order_strength": middle_order_avg,
            "batting_depth": len(features),
        }

    def get_head_to_head_stats(
        self, team1_players: List[Player], team2_players: List[Player]
    ) -> Dict[str, Any]:
        """Calculate head-to-head statistics.

        Args:
            team1_players: Team 1 players
            team2_players: Team 2 players

        Returns:
            H2H statistics
        """
        team1_strength = self.calculate_team_strength(team1_players)
        team2_strength = self.calculate_team_strength(team2_players)

        return {
            "team1_strength": team1_strength,
            "team2_strength": team2_strength,
            "strength_difference": {
                k: team1_strength[k] - team2_strength[k]
                for k in team1_strength.keys()
            },
        }
