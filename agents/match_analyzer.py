"""Match analysis agent."""

from typing import Dict, Any, Optional
from features.schemas import MatchInput
from agents.base import BaseAgent


class MatchAnalyzer(BaseAgent):
    """Analyzes match-specific data."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize match analyzer.

        Args:
            config: Agent configuration
        """
        super().__init__(config)

    def analyze(self, input_data: MatchInput) -> Dict[str, Any]:
        """Analyze match data.

        Args:
            input_data: Match input data

        Returns:
            Match features
        """
        match_info = input_data.match_info

        features = {
            # Format encoding
            "is_t20": 1 if match_info.format.value == "T20" else 0,
            "is_odi": 1 if match_info.format.value == "ODI" else 0,
            "is_test": 1 if match_info.format.value == "TEST" else 0,
            # Time
            "is_day_night": 1 if match_info.is_day_night else 0,
            # Season
            "season": self._extract_year(match_info),
            # Tournament
            "tournament_importance": self._get_tournament_importance(match_info),
            # Toss
            "toss_winner_team1": 1 if match_info.toss_winner == input_data.team1.name else 0,
            "toss_bat_first": 1 if match_info.toss_decision == "bat" else 0,
        }

        return features

    def _extract_year(self, match_info) -> int:
        """Extract year from match date.

        Args:
            match_info: Match information

        Returns:
            Year
        """
        return match_info.date.year

    def _get_tournament_importance(self, match_info) -> float:
        """Get tournament importance score.

        Args:
            match_info: Match information

        Returns:
            Importance score (0-1)
        """
        if not match_info.tournament:
            return 0.5  # Default

        tournament_lower = match_info.tournament.lower()

        # Major tournaments
        if any(
            word in tournament_lower
            for word in ["world cup", "ipl", "t20 world cup", "ashes"]
        ):
            return 1.0
        # Important tournaments
        if any(word in tournament_lower for word in ["champions trophy", "test championship"]):
            return 0.8
        # Bilateral series
        if "vs" in tournament_lower or "v" in tournament_lower:
            return 0.6
        # Default
        return 0.5
