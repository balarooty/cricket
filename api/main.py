"""FastAPI application for cricket prediction API."""

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from datetime import datetime
from contextlib import asynccontextmanager
from loguru import logger
import sys

from api.schemas import (
    PredictionRequest,
    PredictionResponse,
    HealthResponse,
    ErrorResponse,
)
from agents.cricket_agent import CricketPredictionAgent
from features.schemas import MatchInput, Team, Player, PlayerStats, PlayerRole, MatchInfo, MatchFormat, VenueStats, PitchReport
from config.settings import settings

# Configure logger
logger.remove()
logger.add(
    sys.stdout,
    format=settings.LOG_FORMAT,
    level=settings.LOG_LEVEL,
)

# Global agent instance
agent = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown."""
    # Startup
    global agent
    logger.info("Starting Cricket Prediction API")
    agent = CricketPredictionAgent()
    yield
    # Shutdown
    logger.info("Shutting down Cricket Prediction API")


# Initialize FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.VERSION,
    description="ML-based cricket match prediction API",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _convert_api_to_domain(request: PredictionRequest) -> MatchInput:
    """Convert API request to domain model.

    Args:
        request: Prediction request

    Returns:
        MatchInput domain object
    """
    # Convert team1
    team1_players = [
        Player(
            name=p.name,
            role=PlayerRole(p.role.value),
            stats=PlayerStats(**p.stats.model_dump()),
            recent_form=p.recent_form,
            venue_avg=p.venue_avg,
            vs_opponent_avg=p.vs_opponent_avg,
        )
        for p in request.team1.players
    ]
    team1 = Team(
        name=request.team1.name,
        players=team1_players,
        ranking=request.team1.ranking,
        recent_form=request.team1.recent_form,
    )

    # Convert team2
    team2_players = [
        Player(
            name=p.name,
            role=PlayerRole(p.role.value),
            stats=PlayerStats(**p.stats.model_dump()),
            recent_form=p.recent_form,
            venue_avg=p.venue_avg,
            vs_opponent_avg=p.vs_opponent_avg,
        )
        for p in request.team2.players
    ]
    team2 = Team(
        name=request.team2.name,
        players=team2_players,
        ranking=request.team2.ranking,
        recent_form=request.team2.recent_form,
    )

    # Convert venue
    venue = VenueStats(**request.venue.model_dump())

    # Convert match info
    match_info = MatchInfo(**request.match_info.model_dump())

    # Convert pitch report
    pitch_report = None
    if request.pitch_report:
        pitch_report = PitchReport(**request.pitch_report.model_dump())

    return MatchInput(
        team1=team1,
        team2=team2,
        venue=venue,
        match_info=match_info,
        pitch_report=pitch_report,
    )


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version=settings.VERSION,
        timestamp=datetime.utcnow().isoformat() + "Z",
    )


@app.post(
    "/api/v1/predict",
    response_model=PredictionResponse,
    tags=["Predictions"],
    summary="Generate match predictions",
)
async def predict_match(request: PredictionRequest):
    """Generate comprehensive predictions for a cricket match.

    Args:
        request: Match data for prediction

    Returns:
        Complete prediction output including runs, boundaries, wickets, and winner

    Raises:
        HTTPException: If prediction fails
    """
    try:
        logger.info(f"Prediction request for {request.team1.name} vs {request.team2.name}")

        # Convert to domain model
        match_input = _convert_api_to_domain(request)

        # Generate prediction
        if agent is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Prediction agent not initialized",
            )

        prediction = agent.predict(match_input)

        # Convert to response format
        response = PredictionResponse(
            runs_at_overs={
                k: {
                    "over_6": v.over_6,
                    "over_10": v.over_10,
                    "over_15": v.over_15,
                    "over_20": v.over_20,
                }
                for k, v in prediction.runs_at_overs.items()
            },
            total_runs=prediction.total_runs,
            boundaries={
                k: {"fours": v.fours, "sixes": v.sixes}
                for k, v in prediction.boundaries.items()
            },
            wickets={k: int(v) for k, v in prediction.wickets.items()},
            batsmen={
                k: [
                    {
                        "name": b.name,
                        "predicted_runs": b.predicted_runs,
                        "predicted_fours": b.predicted_fours,
                        "predicted_sixes": b.predicted_sixes,
                        "confidence": b.confidence,
                    }
                    for b in v
                ]
                for k, v in prediction.batsmen.items()
            },
            match_winner={
                "team": prediction.match_winner.team,
                "confidence": prediction.match_winner.confidence,
            },
            model_metadata=prediction.model_metadata,
        )

        logger.info("Prediction generated successfully")
        return response

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}",
        )


@app.post(
    "/api/v1/predict/batch",
    response_model=list[PredictionResponse],
    tags=["Predictions"],
    summary="Generate predictions for multiple matches",
)
async def predict_batch(requests: list[PredictionRequest]):
    """Generate predictions for multiple matches.

    Args:
        requests: List of match data for prediction

    Returns:
        List of prediction outputs
    """
    try:
        if agent is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Prediction agent not initialized",
            )

        match_inputs = [_convert_api_to_domain(r) for r in requests]
        predictions = agent.batch_predict(match_inputs)

        # Convert to response format
        responses = []
        for prediction in predictions:
            response = PredictionResponse(
                runs_at_overs={
                    k: {
                        "over_6": v.over_6,
                        "over_10": v.over_10,
                        "over_15": v.over_15,
                        "over_20": v.over_20,
                    }
                    for k, v in prediction.runs_at_overs.items()
                },
                total_runs=prediction.total_runs,
                boundaries={
                    k: {"fours": v.fours, "sixes": v.sixes}
                    for k, v in prediction.boundaries.items()
                },
                wickets={k: int(v) for k, v in prediction.wickets.items()},
                batsmen={
                    k: [
                        {
                            "name": b.name,
                            "predicted_runs": b.predicted_runs,
                            "predicted_fours": b.predicted_fours,
                            "predicted_sixes": b.predicted_sixes,
                            "confidence": b.confidence,
                        }
                        for b in v
                    ]
                    for k, v in prediction.batsmen.items()
                },
                match_winner={
                    "team": prediction.match_winner.team,
                    "confidence": prediction.match_winner.confidence,
                },
                model_metadata=prediction.model_metadata,
            )
            responses.append(response)

        return responses

    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch prediction failed: {str(e)}",
        )


@app.get("/", tags=["General"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": settings.APP_NAME,
        "version": settings.VERSION,
        "description": "ML-based cricket match prediction API",
        "endpoints": {
            "health": "/health",
            "predict": "/api/v1/predict",
            "batch_predict": "/api/v1/predict/batch",
            "docs": "/docs",
        },
    }


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "success": False,
            "message": "Internal server error",
            "detail": str(exc),
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.DEBUG,
    )
