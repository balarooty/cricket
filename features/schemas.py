"""Data schemas for cricket prediction system."""

from pydantic import BaseModel, Field, field_validator
from typing import List, Optional, Dict, Any
from datetime import date
from enum import Enum


class PitchType(str, Enum):
    """Pitch type classification."""

    BATTING = "batting"
    BALANCED = "balanced"
    BOWLING = "bowling"
    SPIN_FRIENDLY = "spin_friendly"
    PACE_FRIENDLY = "pace_friendly"


class MatchFormat(str, Enum):
    """Match format types."""

    T20 = "T20"
    ODI = "ODI"
    TEST = "TEST"


class PlayerRole(str, Enum):
    """Player roles."""

    BATSMAN = "Batsman"
    BOWLER = "Bowler"
    ALL_ROUNDER = "All-rounder"
    WICKET_KEEPER = "Wicket-keeper"


class PlayerStats(BaseModel):
    """Player career statistics."""

    matches: int = Field(ge=0, description="Number of matches played")
    runs: int = Field(ge=0, description="Total runs scored")
    balls_faced: Optional[int] = Field(None, ge=0, description="Balls faced")
    innings: Optional[int] = Field(None, ge=0, description="Innings played")
    not_outs: Optional[int] = Field(None, ge=0, description="Not outs")
    avg: Optional[float] = Field(None, ge=0, description="Batting average")
    sr: Optional[float] = Field(None, ge=0, description="Strike rate")
    hundreds: Optional[int] = Field(default=0, ge=0)
    fifties: Optional[int] = Field(default=0, ge=0)
    fours: Optional[int] = Field(default=0, ge=0, description="Total fours hit")
    sixes: Optional[int] = Field(default=0, ge=0, description="Total sixes hit")
    wickets: Optional[int] = Field(default=0, ge=0)
    economy: Optional[float] = Field(None, ge=0)


class Player(BaseModel):
    """Player information."""

    name: str = Field(..., description="Player name")
    role: PlayerRole = Field(..., description="Player role")
    stats: PlayerStats = Field(..., description="Player statistics")
    recent_form: Optional[List[int]] = Field(
        default=None, description="Runs in last 5 matches"
    )
    venue_avg: Optional[float] = Field(
        None, description="Average at specific venue"
    )
    vs_opponent_avg: Optional[float] = Field(
        None, description="Average against opponent"
    )


class MatchInfo(BaseModel):
    """Match information."""

    format: MatchFormat = Field(..., description="Match format")
    date: date = Field(..., description="Match date")
    is_day_night: bool = Field(default=False, description="Is day/night match")
    season: Optional[str] = Field(None, description="Season/year")
    tournament: Optional[str] = Field(None, description="Tournament name")
    toss_winner: Optional[str] = Field(None, description="Toss winning team")
    toss_decision: Optional[str] = Field(None, description="Bat/Bowl decision")


class VenueStats(BaseModel):
    """Venue historical statistics."""

    name: str
    city: Optional[str] = None
    country: Optional[str] = None
    avg_total_runs: Optional[float] = None
    avg_first_innings_runs: Optional[float] = None
    avg_wickets: Optional[float] = None
    avg_fours: Optional[float] = None
    avg_sixes: Optional[float] = None
    pitch_type: Optional[PitchType] = None
    ground_size: Optional[str] = None  # small, medium, large
    is_day_night_venue: bool = False


class PitchReport(BaseModel):
    """Pitch report information."""

    report_text: str = Field(..., description="Pitch report text")
    pitch_type: Optional[PitchType] = None
    expected_behavior: Optional[str] = Field(
        None, description="Expected pitch behavior"
    )
    weather_condition: Optional[str] = None


class Team(BaseModel):
    """Team information."""

    name: str
    players: List[Player]
    ranking: Optional[int] = Field(None, ge=1, le=100, description="Team ranking")
    recent_form: Optional[List[str]] = Field(
        None, description="Last 5 match results (W/L/D)"
    )


class MatchInput(BaseModel):
    """Complete match input data."""

    team1: Team = Field(..., description="First team")
    team2: Team = Field(..., description="Second team")
    venue: VenueStats = Field(..., description="Venue information")
    match_info: MatchInfo = Field(..., description="Match details")
    pitch_report: Optional[PitchReport] = Field(None, description="Pitch report")

    @field_validator("team1", "team2")
    def validate_teams(cls, v, info):
        """Validate team has required players."""
        if len(v.players) < 1:
            raise ValueError("Team must have at least one player")
        return v


class RunsAtOvers(BaseModel):
    """Runs prediction at specific overs."""

    over_6: float
    over_10: float
    over_15: float
    over_20: float


class Boundaries(BaseModel):
    """Boundary predictions."""

    fours: float
    sixes: float


class BatsmenPrediction(BaseModel):
    """Individual batsman prediction."""

    name: str
    predicted_runs: float = Field(ge=0)
    predicted_fours: float = Field(ge=0)
    predicted_sixes: float = Field(ge=0)
    confidence: float = Field(default=0.7, ge=0, le=1)


class MatchWinner(BaseModel):
    """Match winner prediction."""

    team: str
    confidence: float = Field(ge=0, le=1)


class PredictionOutput(BaseModel):
    """Complete prediction output."""

    runs_at_overs: Dict[str, RunsAtOvers] = Field(
        ..., description="Runs at different overs for both teams"
    )
    total_runs: Dict[str, float] = Field(..., description="Total runs for both teams")
    boundaries: Dict[str, Boundaries] = Field(
        ..., description="Boundary predictions for both teams"
    )
    wickets: Dict[str, float] = Field(
        ..., description="Wickets prediction for both teams"
    )
    batsmen: Dict[str, List[BatsmenPrediction]] = Field(
        ..., description="Individual batsmen predictions"
    )
    match_winner: MatchWinner = Field(..., description="Match winner prediction")
    model_metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Model metadata"
    )


class GroundFeatures(BaseModel):
    """Features extracted from ground analysis."""

    venue_avg_runs: float
    venue_avg_wickets: float
    venue_avg_fours: float
    venue_avg_sixes: float
    pitch_type_encoded: int
    ground_size_encoded: int
    is_day_night: int
    home_advantage: int


class PlayerFeatures(BaseModel):
    """Features for a player."""

    batting_avg: float
    strike_rate: float
    recent_form_avg: float
    venue_avg: float
    vs_opponent_avg: float
    boundary_rate: float
    role_batsman: int
    role_bowler: int
    role_allrounder: int
    role_wicketkeeper: int


class FeatureVector(BaseModel):
    """Complete feature vector for prediction."""

    team1_features: List[PlayerFeatures]
    team2_features: List[PlayerFeatures]
    ground_features: GroundFeatures
    match_features: Dict[str, Any]


class ModelMetadata(BaseModel):
    """Model metadata."""

    model_name: str
    model_version: str
    trained_date: Optional[date] = None
    last_updated: date
    training_samples: int
    feature_count: int
    performance_metrics: Dict[str, float]


class PredictionConfidence(BaseModel):
    """Prediction confidence intervals."""

    lower_bound: float
    upper_bound: float
    confidence_level: float = 0.95
