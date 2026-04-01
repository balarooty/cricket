"""Data loading utilities."""

import json
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional
from loguru import logger


class DataLoader:
    """Load and process cricket data."""

    def __init__(self, data_dir: str = "data/raw"):
        """Initialize data loader.

        Args:
            data_dir: Directory containing data files
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def load_json(self, file_name: str) -> Dict[str, Any]:
        """Load JSON file.

        Args:
            file_name: Name of JSON file

        Returns:
            Parsed JSON data
        """
        file_path = self.data_dir / file_name
        if not file_path.exists():
            logger.warning(f"File not found: {file_path}")
            return {}

        with open(file_path, "r") as f:
            return json.load(f)

    def load_csv(self, file_name: str) -> pd.DataFrame:
        """Load CSV file.

        Args:
            file_name: Name of CSV file

        Returns:
            DataFrame with CSV data
        """
        file_path = self.data_dir / file_name
        if not file_path.exists():
            logger.warning(f"File not found: {file_path}")
            return pd.DataFrame()

        return pd.read_csv(file_path)

    def save_json(self, data: Dict[str, Any], file_name: str) -> None:
        """Save data to JSON file.

        Args:
            data: Data to save
            file_name: Name of output file
        """
        file_path = self.data_dir / file_name
        file_path.parent.mkdir(parents=True, exist_ok=True)

        with open(file_path, "w") as f:
            json.dump(data, f, indent=2)

        logger.info(f"Data saved to {file_path}")

    def save_csv(self, data: pd.DataFrame, file_name: str) -> None:
        """Save DataFrame to CSV file.

        Args:
            data: DataFrame to save
            file_name: Name of output file
        """
        file_path = self.data_dir / file_name
        file_path.parent.mkdir(parents=True, exist_ok=True)

        data.to_csv(file_path, index=False)
        logger.info(f"Data saved to {file_path}")

    def load_historical_matches(self) -> pd.DataFrame:
        """Load historical match data.

        Returns:
            DataFrame with match data
        """
        return self.load_csv("historical_matches.csv")

    def load_player_stats(self) -> pd.DataFrame:
        """Load player statistics.

        Returns:
            DataFrame with player stats
        """
        return self.load_csv("player_stats.csv")

    def load_venue_stats(self) -> pd.DataFrame:
        """Load venue statistics.

        Returns:
            DataFrame with venue stats
        """
        return self.load_csv("venue_stats.csv")


def create_sample_match_data() -> Dict[str, Any]:
    """Create sample match data for testing.

    Returns:
        Sample match data dictionary
    """
    return {
        "team1": {
            "name": "India",
            "players": [
                {
                    "name": "Virat Kohli",
                    "role": "Batsman",
                    "stats": {
                        "matches": 115,
                        "runs": 4008,
                        "balls_faced": 2810,
                        "innings": 107,
                        "not_outs": 31,
                        "avg": 52.73,
                        "sr": 142.62,
                        "hundreds": 1,
                        "fifties": 37,
                        "fours": 357,
                        "sixes": 117,
                    },
                    "recent_form": [50, 82, 12, 64, 101],
                    "venue_avg": 45.5,
                    "vs_opponent_avg": 48.2,
                },
                {
                    "name": "Rohit Sharma",
                    "role": "Batsman",
                    "stats": {
                        "matches": 148,
                        "runs": 3974,
                        "balls_faced": 2810,
                        "innings": 143,
                        "not_outs": 32,
                        "avg": 31.79,
                        "sr": 141.39,
                        "hundreds": 5,
                        "fifties": 29,
                        "fours": 435,
                        "sixes": 190,
                    },
                    "recent_form": [0, 121, 15, 48, 71],
                    "venue_avg": 38.4,
                    "vs_opponent_avg": 42.1,
                },
            ],
            "ranking": 1,
            "recent_form": ["W", "W", "L", "W", "W"],
        },
        "team2": {
            "name": "Australia",
            "players": [
                {
                    "name": "David Warner",
                    "role": "Batsman",
                    "stats": {
                        "matches": 110,
                        "runs": 3127,
                        "balls_faced": 2210,
                        "innings": 105,
                        "not_outs": 20,
                        "avg": 33.86,
                        "sr": 141.52,
                        "hundreds": 1,
                        "fifties": 22,
                        "fours": 312,
                        "sixes": 95,
                    },
                    "recent_form": [35, 81, 12, 0, 49],
                    "venue_avg": 32.5,
                    "vs_opponent_avg": 38.7,
                },
                {
                    "name": "Steve Smith",
                    "role": "Batsman",
                    "stats": {
                        "matches": 63,
                        "runs": 1028,
                        "balls_faced": 780,
                        "innings": 58,
                        "not_outs": 14,
                        "avg": 22.78,
                        "sr": 131.79,
                        "hundreds": 0,
                        "fifties": 5,
                        "fours": 88,
                        "sixes": 21,
                    },
                    "recent_form": [35, 12, 9, 44, 22],
                    "venue_avg": 28.3,
                    "vs_opponent_avg": 31.2,
                },
            ],
            "ranking": 2,
            "recent_form": ["W", "L", "W", "L", "W"],
        },
        "venue": {
            "name": "Melbourne Cricket Ground",
            "city": "Melbourne",
            "country": "Australia",
            "avg_total_runs": 158.5,
            "avg_first_innings_runs": 162.0,
            "avg_wickets": 6.2,
            "avg_fours": 17.5,
            "avg_sixes": 8.3,
            "pitch_type": "balanced",
            "ground_size": "large",
            "is_day_night_venue": True,
        },
        "match_info": {
            "format": "T20",
            "date": "2024-02-15",
            "is_day_night": True,
            "season": "2024",
            "tournament": "India vs Australia T20 Series",
            "toss_winner": "India",
            "toss_decision": "bat",
        },
        "pitch_report": {
            "report_text": "The MCG pitch is expected to be balanced with good bounce and carry. The surface is hard and even, which should favor both batsmen and bowlers. There might be some assistance for the pacers early on under lights. The dimensions are large, so boundaries won't be easy.",
            "pitch_type": "balanced",
            "expected_behavior": "Competitive match with par score around 160",
            "weather_condition": "Clear, 22°C",
        },
    }
