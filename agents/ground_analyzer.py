"""Ground and pitch analysis agent."""

from typing import Dict, Any, Optional
from features.schemas import (
    MatchInput,
    GroundFeatures,
    PitchType,
    VenueStats,
    PitchReport,
)
from agents.base import BaseAgent
import re


class GroundAnalyzer(BaseAgent):
    """Analyzes ground statistics and pitch reports."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize ground analyzer.

        Args:
            config: Agent configuration
        """
        super().__init__(config)
        self.pitch_keywords = {
            PitchType.BATTING: [
                "flat",
                "batting",
                "high scoring",
                "belter",
                "road",
                "good bounce",
            ],
            PitchType.BOWLING: [
                "bowling",
                "seam",
                "green top",
                "fresh",
                "help bowlers",
                "difficult to bat",
            ],
            PitchType.BALANCED: [
                "balanced",
                "even",
                "competitive",
                "sporting",
                "fair",
            ],
            PitchType.SPIN_FRIENDLY: [
                "spin",
                "turn",
                "deteriorate",
                "cracks",
                "dry",
                "dust",
            ],
            PitchType.PACE_FRIENDLY: [
                "pace",
                "bounce",
                "seam",
                "swing",
                "grass",
            ],
        }

        self.ground_size_mapping = {
            "small": 0,
            "medium": 1,
            "large": 2,
        }

        self.pitch_type_mapping = {
            PitchType.BOWLING: 0,
            PitchType.BALANCED: 1,
            PitchType.BATTING: 2,
            PitchType.SPIN_FRIENDLY: 3,
            PitchType.PACE_FRIENDLY: 4,
        }

    def analyze(self, input_data: MatchInput) -> GroundFeatures:
        """Analyze ground and pitch data.

        Args:
            input_data: Match input data

        Returns:
            Ground features
        """
        venue = input_data.venue
        pitch_report = input_data.pitch_report
        match_info = input_data.match_info

        # Extract venue stats
        venue_avg_runs = self._get_venue_avg_runs(venue)
        venue_avg_wickets = self._get_venue_avg_wickets(venue)
        venue_avg_fours = self._get_venue_avg_fours(venue)
        venue_avg_sixes = self._get_venue_avg_sixes(venue)

        # Analyze pitch report
        pitch_type = self._analyze_pitch_type(pitch_report, venue)

        # Encode features
        pitch_type_encoded = self._encode_pitch_type(pitch_type)
        ground_size_encoded = self._encode_ground_size(venue.ground_size)
        is_day_night = 1 if match_info.is_day_night else 0

        # Home advantage (assuming team1 is home if not specified)
        home_advantage = 1  # Can be made configurable

        return GroundFeatures(
            venue_avg_runs=venue_avg_runs,
            venue_avg_wickets=venue_avg_wickets,
            venue_avg_fours=venue_avg_fours,
            venue_avg_sixes=venue_avg_sixes,
            pitch_type_encoded=pitch_type_encoded,
            ground_size_encoded=ground_size_encoded,
            is_day_night=is_day_night,
            home_advantage=home_advantage,
        )

    def _get_venue_avg_runs(self, venue: VenueStats) -> float:
        """Get average runs at venue.

        Args:
            venue: Venue statistics

        Returns:
            Average runs (default 160 for T20)
        """
        if venue.avg_total_runs:
            return venue.avg_total_runs
        # Default based on format
        return 160.0  # T20 average

    def _get_venue_avg_wickets(self, venue: VenueStats) -> float:
        """Get average wickets at venue.

        Args:
            venue: Venue statistics

        Returns:
            Average wickets (default 6 for T20)
        """
        if venue.avg_wickets:
            return venue.avg_wickets
        return 6.0

    def _get_venue_avg_fours(self, venue: VenueStats) -> float:
        """Get average fours at venue.

        Args:
            venue: Venue statistics

        Returns:
            Average fours (default 18 for T20)
        """
        if venue.avg_fours:
            return venue.avg_fours
        return 18.0

    def _get_venue_avg_sixes(self, venue: VenueStats) -> float:
        """Get average sixes at venue.

        Args:
            venue: Venue statistics

        Returns:
            Average sixes (default 8 for T20)
        """
        if venue.avg_sixes:
            return venue.avg_sixes
        return 8.0

    def _analyze_pitch_type(
        self, pitch_report: Optional[PitchReport], venue: VenueStats
    ) -> PitchType:
        """Analyze pitch report to determine pitch type.

        Args:
            pitch_report: Pitch report data
            venue: Venue statistics

        Returns:
            Pitch type
        """
        # Use venue data if available
        if venue.pitch_type:
            return venue.pitch_type

        # Analyze pitch report text
        if pitch_report and pitch_report.report_text:
            return self._classify_pitch_from_text(pitch_report.report_text)

        # Default to balanced
        return PitchType.BALANCED

    def _classify_pitch_from_text(self, text: str) -> PitchType:
        """Classify pitch type from text description.

        Args:
            text: Pitch report text

        Returns:
            Classified pitch type
        """
        text_lower = text.lower()
        scores = {}

        for pitch_type, keywords in self.pitch_keywords.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            scores[pitch_type] = score

        # Return pitch type with highest score
        max_pitch_type = max(scores, key=scores.get)
        if scores[max_pitch_type] > 0:
            return max_pitch_type

        return PitchType.BALANCED

    def _encode_pitch_type(self, pitch_type: PitchType) -> int:
        """Encode pitch type to integer.

        Args:
            pitch_type: Pitch type enum

        Returns:
            Encoded integer
        """
        return self.pitch_type_mapping.get(pitch_type, 1)  # Default balanced

    def _encode_ground_size(self, ground_size: Optional[str]) -> int:
        """Encode ground size to integer.

        Args:
            ground_size: Ground size string

        Returns:
            Encoded integer (1 = medium)
        """
        if not ground_size:
            return 1  # Default medium
        return self.ground_size_mapping.get(ground_size.lower(), 1)

    def extract_additional_features(
        self, input_data: MatchInput
    ) -> Dict[str, Any]:
        """Extract additional ground-related features.

        Args:
            input_data: Match input data

        Returns:
            Additional features dictionary
        """
        venue = input_data.venue
        features = {
            "venue_name_hash": hash(venue.name) % 1000,
            "city_hash": hash(venue.city or "") % 100,
            "is_home_venue": 1 if venue.country == "India" else 0,  # Example
            "tournament_stage": self._infer_tournament_stage(input_data),
        }
        return features

    def _infer_tournament_stage(self, input_data: MatchInput) -> int:
        """Infer tournament stage from match info.

        Args:
            input_data: Match input data

        Returns:
            Tournament stage (0=group, 1=knockout)
        """
        # Simple heuristic - can be enhanced
        return 0  # Default group stage
