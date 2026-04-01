"""CLI interface for cricket predictions."""

import json
import sys
from pathlib import Path
from typing import Optional
import typer
from loguru import logger

from agents.cricket_agent import CricketPredictionAgent
from features.schemas import MatchInput, Team, Player, PlayerStats, PlayerRole, MatchInfo, MatchFormat, VenueStats, PitchReport

app = typer.Typer(help="Cricket Match Prediction CLI")


def load_json_file(file_path: str) -> dict:
    """Load JSON file.

    Args:
        file_path: Path to JSON file

    Returns:
        Parsed JSON data
    """
    path = Path(file_path)
    if not path.exists():
        typer.echo(f"Error: File not found: {file_path}")
        raise typer.Exit(1)

    with open(path, "r") as f:
        return json.load(f)


def convert_dict_to_match_input(data: dict) -> MatchInput:
    """Convert dictionary to MatchInput.

    Args:
        data: Dictionary data

    Returns:
        MatchInput object
    """
    # Convert team1
    team1_players = []
    for p in data["team1"]["players"]:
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
        name=data["team1"]["name"],
        players=team1_players,
        ranking=data["team1"].get("ranking"),
        recent_form=data["team1"].get("recent_form"),
    )

    # Convert team2
    team2_players = []
    for p in data["team2"]["players"]:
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
        name=data["team2"]["name"],
        players=team2_players,
        ranking=data["team2"].get("ranking"),
        recent_form=data["team2"].get("recent_form"),
    )

    # Convert venue
    venue = VenueStats(**data["venue"])

    # Convert match info
    match_info = MatchInfo(**data["match_info"])

    # Convert pitch report if present
    pitch_report = None
    if "pitch_report" in data and data["pitch_report"]:
        pitch_report = PitchReport(**data["pitch_report"])

    return MatchInput(
        team1=team1,
        team2=team2,
        venue=venue,
        match_info=match_info,
        pitch_report=pitch_report,
    )


@app.command()
def predict(
    input_file: str = typer.Option(..., "--input", "-i", help="Input JSON file path"),
    output_file: Optional[str] = typer.Option(None, "--output", "-o", help="Output JSON file path"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output"),
):
    """Generate predictions for a cricket match.

    Example:
        cricket-cli predict --input match_data.json --output predictions.json
    """
    if verbose:
        logger.add(sys.stdout, level="INFO")

    try:
        # Load input data
        typer.echo(f"Loading input data from {input_file}...")
        data = load_json_file(input_file)

        # Convert to MatchInput
        match_input = convert_dict_to_match_input(data)

        # Initialize agent
        typer.echo("Initializing prediction agent...")
        agent = CricketPredictionAgent()

        # Generate prediction
        typer.echo(f"Generating predictions for {match_input.team1.name} vs {match_input.team2.name}...")
        prediction = agent.predict(match_input)

        # Convert to dict for JSON output
        output = {
            "runs_at_overs": {
                k: {
                    "over_6": v.over_6,
                    "over_10": v.over_10,
                    "over_15": v.over_15,
                    "over_20": v.over_20,
                }
                for k, v in prediction.runs_at_overs.items()
            },
            "total_runs": prediction.total_runs,
            "boundaries": {
                k: {"fours": v.fours, "sixes": v.sixes}
                for k, v in prediction.boundaries.items()
            },
            "wickets": {k: int(v) for k, v in prediction.wickets.items()},
            "batsmen": {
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
            "match_winner": {
                "team": prediction.match_winner.team,
                "confidence": prediction.match_winner.confidence,
            },
            "model_metadata": prediction.model_metadata,
        }

        # Output results
        if output_file:
            with open(output_file, "w") as f:
                json.dump(output, f, indent=2)
            typer.echo(f"✓ Predictions saved to {output_file}")
        else:
            typer.echo("\n" + "="*50)
            typer.echo("PREDICTION RESULTS")
            typer.echo("="*50)

            # Runs at overs
            typer.echo("\n📊 Runs at Overs:")
            for team, runs in output["runs_at_overs"].items():
                typer.echo(f"  {team}:")
                typer.echo(f"    6 overs:  {runs['over_6']}")
                typer.echo(f"    10 overs: {runs['over_10']}")
                typer.echo(f"    15 overs: {runs['over_15']}")
                typer.echo(f"    20 overs: {runs['over_20']}")

            # Total runs
            typer.echo("\n🏏 Total Runs:")
            for team, runs in output["total_runs"].items():
                typer.echo(f"  {team}: {runs}")

            # Boundaries
            typer.echo("\n🎯 Boundaries:")
            for team, bounds in output["boundaries"].items():
                typer.echo(f"  {team}: {bounds['fours']} fours, {bounds['sixes']} sixes")

            # Wickets
            typer.echo("\n🎳 Wickets:")
            for team, wickets in output["wickets"].items():
                typer.echo(f"  {team}: {wickets}")

            # Match winner
            typer.echo("\n🏆 Match Winner:")
            winner = output["match_winner"]
            typer.echo(f"  Team: {winner['team']}")
            typer.echo(f"  Confidence: {winner['confidence']:.2%}")

        typer.echo("\n✓ Prediction completed successfully!")

    except Exception as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1)


@app.command()
def interactive():
    """Interactive mode for entering match data."""
    typer.echo("Interactive mode - Enter match details")
    typer.echo("="*50)

    # Simple example - can be expanded
    typer.echo("\nThis is a placeholder for interactive mode.")
    typer.echo("For now, please use the --input option with a JSON file.")


@app.command()
def version():
    """Show version information."""
    typer.echo("Cricket Prediction CLI v1.0.0")


if __name__ == "__main__":
    app()
