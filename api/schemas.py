"""API request/response schemas."""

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


class PlayerStatsInput(BaseModel):
    """Player statistics input."""

    matches: int = Field(..., ge=0, description="Number of matches played")
    runs: int = Field(..., ge=0, description="Total runs scored")
    balls_faced: Optional[int] = Field(None, ge=0)
    innings: Optional[int] = Field(None, ge=0)
    not_outs: Optional[int] = Field(None, ge=0)
    avg: Optional[float] = Field(None, ge=0)
    sr: Optional[float] = Field(None, ge=0)
    hundreds: Optional[int] = Field(default=0, ge=0)
    fifties: Optional[int] = Field(default=0, ge=0)
    fours: Optional[int] = Field(default=0, ge=0)
    sixes: Optional[int] = Field(default=0, ge=0)
    wickets: Optional[int] = Field(default=0, ge=0)
    economy: Optional[float] = Field(None, ge=0)


class PlayerInput(BaseModel):
    """Player input data."""

    name: str = Field(..., description="Player name")
    role: PlayerRole = Field(..., description="Player role")
    stats: PlayerStatsInput = Field(..., description="Player statistics")
    recent_form: Optional[List[int]] = Field(None, max_length=10)
    venue_avg: Optional[float] = Field(None, ge=0)
    vs_opponent_avg: Optional[float] = Field(None, ge=0)


class MatchInfoInput(BaseModel):
    """Match information input."""

    format: MatchFormat = Field(..., description="Match format")
    date: date = Field(..., description="Match date")
    is_day_night: bool = Field(default=False)
    season: Optional[str] = Field(None)
    tournament: Optional[str] = Field(None)
    toss_winner: Optional[str] = Field(None)
    toss_decision: Optional[str] = Field(None)


class VenueStatsInput(BaseModel):
    """Venue statistics input."""

    name: str = Field(..., description="Venue name")
    city: Optional[str] = Field(None)
    country: Optional[str] = Field(None)
    avg_total_runs: Optional[float] = Field(None, ge=0)
    avg_first_innings_runs: Optional[float] = Field(None, ge=0)
    avg_wickets: Optional[float] = Field(None, ge=0)
    avg_fours: Optional[float] = Field(None, ge=0)
    avg_sixes: Optional[float] = Field(None, ge=0)
    pitch_type: Optional[PitchType] = Field(None)
    ground_size: Optional[str] = Field(None)
    is_day_night_venue: bool = False


class PitchReportInput(BaseModel):
    """Pitch report input."""

    report_text: str = Field(..., description="Pitch report text")
    pitch_type: Optional[PitchType] = Field(None)
    expected_behavior: Optional[str] = Field(None)
    weather_condition: Optional[str] = Field(None)


class TeamInput(BaseModel):
    """Team input data."""

    name: str = Field(..., description="Team name")
    players: List[PlayerInput] = Field(..., min_length=1, description="Team players")
    ranking: Optional[int] = Field(None, ge=1, le=100)
    recent_form: Optional[List[str]] = Field(None, max_length=10)


class PredictionRequest(BaseModel):
    """Prediction request."""

    team1: TeamInput = Field(..., description="First team")
    team2: TeamInput = Field(..., description="Second team")
    venue: VenueStatsInput = Field(..., description="Venue information")
    match_info: MatchInfoInput = Field(..., description="Match details")
    pitch_report: Optional[PitchReportInput] = Field(None, description="Pitch report")

    @field_validator("team1", "team2")
    def validate_teams(cls, v):
        """Validate teams have players."""
        if not v.players or len(v.players) == 0:
            raise ValueError("Team must have at least one player")
        return v


class RunsAtOversResponse(BaseModel):
    """Runs at overs response."""

    over_6: float
    over_10: float
    over_15: float
    over_20: float


class BoundariesResponse(BaseModel):
    """Boundaries response."""

    fours: int
    sixes: int


class BatsmenPredictionResponse(BaseModel):
    """Batsmen prediction response."""

    name: str
    predicted_runs: float
    predicted_fours: int
    predicted_sixes: int
    confidence: float


class MatchWinnerResponse(BaseModel):
    """Match winner response."""

    team: str
    confidence: float
    team1_probability: Optional[float] = None
    team2_probability: Optional[float] = None
    method: Optional[str] = None


class PredictionResponse(BaseModel):
    """Prediction response."""

    runs_at_overs: Dict[str, RunsAtOversResponse]
    total_runs: Dict[str, float]
    boundaries: Dict[str, BoundariesResponse]
    wickets: Dict[str, int]
    batsmen: Dict[str, List[BatsmenPredictionResponse]]
    match_winner: MatchWinnerResponse
    model_metadata: Dict[str, Any]
    success: bool = True
    message: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str
    timestamp: str


class ErrorResponse(BaseModel):
    """Error response."""

    success: bool = False
    message: str
    detail: Optional[str] = None
    error_code: Optional[str] = None
