"""Test script for cricket prediction agent."""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from agents.cricket_agent import CricketPredictionAgent
from utils.data_loader import create_sample_match_data
from utils.logger import setup_logger


def test_prediction():
    """Test the prediction agent with sample data."""
    # Setup logging
    logger = setup_logger(log_level="INFO")

    logger.info("Starting cricket prediction agent test")

    # Create sample data
    match_data = create_sample_match_data()

    # Initialize agent
    logger.info("Initializing CricketPredictionAgent...")
    agent = CricketPredictionAgent()

    # Convert to domain model
    from features.schemas import (
        MatchInput,
        Team,
        Player,
        PlayerStats,
        PlayerRole,
        MatchInfo,
        MatchFormat,
        VenueStats,
        PitchReport,
    )

    # Convert team1
    team1_players = []
    for p in match_data["team1"]["players"]:
        player_stats = PlayerStats(**p["stats"])
        player = Player(
            name=p["name"],
            role=PlayerRole(p["role"]),
            stats=player_stats,
            recent_form=p.get("recent_form"),
            venue_avg=p.get("venue_avg"),
            vs_opponent_avg=p.get("vs_opponent_avg"),
        )
        team1_players.append(player)

    team1 = Team(
        name=match_data["team1"]["name"],
        players=team1_players,
        ranking=match_data["team1"].get("ranking"),
        recent_form=match_data["team1"].get("recent_form"),
    )

    # Convert team2
    team2_players = []
    for p in match_data["team2"]["players"]:
        player_stats = PlayerStats(**p["stats"])
        player = Player(
            name=p["name"],
            role=PlayerRole(p["role"]),
            stats=player_stats,
            recent_form=p.get("recent_form"),
            venue_avg=p.get("venue_avg"),
            vs_opponent_avg=p.get("vs_opponent_avg"),
        )
        team2_players.append(player)

    team2 = Team(
        name=match_data["team2"]["name"],
        players=team2_players,
        ranking=match_data["team2"].get("ranking"),
        recent_form=match_data["team2"].get("recent_form"),
    )

    # Convert other components
    venue = VenueStats(**match_data["venue"])
    match_info = MatchInfo(**match_data["match_info"])
    pitch_report = PitchReport(**match_data["pitch_report"])

    match_input = MatchInput(
        team1=team1,
        team2=team2,
        venue=venue,
        match_info=match_info,
        pitch_report=pitch_report,
    )

    logger.info(
        f"Predicting match: {team1.name} vs {team2.name} at {venue.name}"
    )

    # Generate prediction
    prediction = agent.predict(match_input)

    # Display results
    logger.info("="*60)
    logger.info("PREDICTION RESULTS")
    logger.info("="*60)

    logger.info(f"\n📊 Runs at Overs:")
    for team, runs in prediction.runs_at_overs.items():
        logger.info(f"  {team}:")
        logger.info(f"    6 overs:  {runs.over_6}")
        logger.info(f"    10 overs: {runs.over_10}")
        logger.info(f"    15 overs: {runs.over_15}")
        logger.info(f"    20 overs: {runs.over_20}")

    logger.info(f"\n🏏 Total Runs:")
    for team, runs in prediction.total_runs.items():
        logger.info(f"  {team}: {runs}")

    logger.info(f"\n🎯 Boundaries:")
    for team, bounds in prediction.boundaries.items():
        logger.info(f"  {team}: {bounds.fours} fours, {bounds.sixes} sixes")

    logger.info(f"\n🎳 Wickets:")
    for team, wickets in prediction.wickets.items():
        logger.info(f"  {team}: {int(wickets)}")

    logger.info(f"\n👨‍💼 Batsmen Predictions:")
    for team, batsmen in prediction.batsmen.items():
        logger.info(f"  {team}:")
        for batsman in batsmen:
            logger.info(
                f"    {batsman.name}: {batsman.predicted_runs} runs, "
                f"{batsman.predicted_fours} fours, {batsman.predicted_sixes} sixes"
            )

    logger.info(f"\n🏆 Match Winner:")
    logger.info(f"  Team: {prediction.match_winner.team}")
    logger.info(f"  Confidence: {prediction.match_winner.confidence:.2%}")

    logger.info("\n✓ Test completed successfully!")
    return prediction


if __name__ == "__main__":
    test_prediction()
