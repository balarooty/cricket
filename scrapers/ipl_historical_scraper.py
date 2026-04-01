"""
IPL Historical Data Generator
Creates synthetic historical IPL data for training when real data is not available
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime, timedelta
from loguru import logger
import random


class IPLHistoricalDataGenerator:
    """Generate synthetic IPL historical data for testing and development."""

    def __init__(self, output_dir: str = "data/raw/ipl"):
        """Initialize generator.

        Args:
            output_dir: Directory to save data
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.teams = {
            "CSK": "Chennai Super Kings",
            "MI": "Mumbai Indians",
            "RCB": "Royal Challengers Bangalore",
            "KKR": "Kolkata Knight Riders",
            "SRH": "Sunrisers Hyderabad",
            "DC": "Delhi Capitals",
            "PBKS": "Punjab Kings",
            "RR": "Rajasthan Royals",
            "GT": "Gujarat Titans",
            "LSG": "Lucknow Super Giants",
        }

        self.venues = {
            "M. Chinnaswamy Stadium, Bangalore": {"avg": 175, "batting": True},
            "Wankhede Stadium, Mumbai": {"avg": 180, "batting": True},
            "Eden Gardens, Kolkata": {"avg": 165, "balanced": True},
            "MA Chidambaram Stadium, Chennai": {"avg": 160, "bowling": True},
            "Arun Jaitley Stadium, Delhi": {"avg": 170, "balanced": True},
            "Rajiv Gandhi International Stadium, Hyderabad": {"avg": 165, "balanced": True},
            "Sawai Mansingh Stadium, Jaipur": {"avg": 175, "batting": True},
            "Punjab Cricket Association Stadium, Mohali": {"avg": 172, "batting": True},
            "Narendra Modi Stadium, Ahmedabad": {"avg": 168, "balanced": True},
            "Brabourne Stadium, Mumbai": {"avg": 178, "batting": True},
        }

        self.seasons = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024]

        logger.info("IPLHistoricalDataGenerator initialized")

    def generate_matches(self, matches_per_season: int = 60) -> pd.DataFrame:
        """Generate synthetic IPL match data.

        Args:
            matches_per_season: Number of matches per season

        Returns:
            DataFrame with match data
        """
        matches = []
        match_id = 1

        for season in self.seasons:
            # Generate round-robin matches between all teams
            teams_list = list(self.teams.keys())

            for i in range(len(teams_list)):
                for j in range(i + 1, len(teams_list)):
                    # Play twice (home and away)
                    for _ in range(2):
                        team1 = teams_list[i]
                        team2 = teams_list[j]

                        # Random venue
                        venue = random.choice(list(self.venues.keys()))

                        # Generate match date
                        match_date = self._generate_match_date(season)

                        # Generate scores
                        scores = self._generate_scores(venue, team1, team2)

                        # Determine winner
                        winner = team1 if scores['team1_runs'] > scores['team2_runs'] else team2
                        win_margin = self._calculate_win_margin(scores)

                        match = {
                            'match_id': match_id,
                            'season': season,
                            'match_number': f"{random.randint(1, 74):d}",
                            'date': match_date.strftime('%Y-%m-%d'),
                            'team1': team1,
                            'team2': team2,
                            'team1_full_name': self.teams[team1],
                            'team2_full_name': self.teams[team2],
                            'venue': venue,
                            'format': 'T20',
                            'tournament': 'IPL',
                            'team1_runs': scores['team1_runs'],
                            'team1_wickets': scores['team1_wickets'],
                            'team1_overs': scores['team1_overs'],
                            'team2_runs': scores['team2_runs'],
                            'team2_wickets': scores['team2_wickets'],
                            'team2_overs': scores['team2_overs'],
                            'total_runs': scores['team1_runs'] + scores['team2_runs'],
                            'winner': winner,
                            'winner_full_name': self.teams[winner],
                            'win_margin': win_margin,
                            'toss_winner': random.choice([team1, team2]),
                            'toss_decision': random.choice(['bat', 'field']),
                            'player_of_match': random.choice(list(self.teams.values())),
                        }

                        matches.append(match)
                        match_id += 1

                        if len(matches) >= matches_per_season * len(self.seasons):
                            break

                    if len(matches) >= matches_per_season * len(self.seasons):
                        break

                if len(matches) >= matches_per_season * len(self.seasons):
                    break

        df = pd.DataFrame(matches)
        logger.info(f"Generated {len(df)} synthetic IPL matches")
        return df

    def _generate_match_date(self, season: int) -> datetime:
        """Generate random match date for season.

        Args:
            season: IPL season year

        Returns:
            Datetime object
        """
        # IPL typically runs March-May
        start_date = datetime(season, 3, 15)
        end_date = datetime(season, 5, 30)

        random_days = random.randint(0, (end_date - start_date).days)
        return start_date + timedelta(days=random_days)

    def _generate_scores(self, venue: str, team1: str, team2: str) -> Dict[str, Any]:
        """Generate realistic scores for a match.

        Args:
            venue: Venue name
            team1: Team 1 abbreviation
            team2: Team 2 abbreviation

        Returns:
            Dictionary with scores
        """
        venue_stats = self.venues[venue]
        base_score = venue_stats['avg']

        # Add randomness
        score1_variance = random.randint(-20, 20)
        score2_variance = random.randint(-20, 20)

        # Team strength adjustments (random)
        team1_strength = random.uniform(0.9, 1.1)
        team2_strength = random.uniform(0.9, 1.1)

        # Calculate scores
        team1_runs = int((base_score + score1_variance) * team1_strength)
        team2_runs = int((base_score + score2_variance) * team2_strength)

        # Ensure realistic range
        team1_runs = max(120, min(220, team1_runs))
        team2_runs = max(120, min(220, team2_runs))

        # Generate wickets
        team1_wickets = random.randint(3, 10) if team1_runs < 200 else random.randint(0, 6)
        team2_wickets = random.randint(3, 10) if team2_runs < 200 else random.randint(0, 6)

        # Generate overs (some matches might not reach 20 overs)
        team1_overs = 20.0 if team1_wickets < 10 else round(random.uniform(15.0, 19.5), 1)
        team2_overs = 20.0 if team2_wickets < 10 else round(random.uniform(15.0, 19.5), 1)

        return {
            'team1_runs': team1_runs,
            'team1_wickets': team1_wickets,
            'team1_overs': team1_overs,
            'team2_runs': team2_runs,
            'team2_wickets': team2_wickets,
            'team2_overs': team2_overs,
        }

    def _calculate_win_margin(self, scores: Dict[str, Any]) -> str:
        """Calculate win margin.

        Args:
            scores: Score dictionary

        Returns:
            Win margin string
        """
        run_diff = abs(scores['team1_runs'] - scores['team2_runs'])

        # If chasing team won, it's by wickets
        # If defending team won, it's by runs
        # Simplified logic
        if scores['team1_overs'] == 20.0:
            return f"{run_diff} runs"
        else:
            wickets_remaining = 10 - scores['team1_wickets']
            return f"{wickets_remaining} wickets"

    def generate_player_stats(self, matches_df: pd.DataFrame) -> pd.DataFrame:
        """Generate player statistics from matches.

        Args:
            matches_df: Match DataFrame

        Returns:
            Player stats DataFrame
        """
        players = []

        # Generate stats for each team
        for team_abbr, team_name in self.teams.items():
            # Get team matches
            team_matches = matches_df[
                (matches_df['team1'] == team_abbr) | (matches_df['team2'] == team_abbr)
            ]

            # Calculate stats
            total_matches = len(team_matches)
            wins = len(team_matches[team_matches['winner'] == team_abbr])

            # Generate realistic player stats
            players.append({
                'player_id': f"{team_abbr}_STAR",
                'name': f"Star Player {team_abbr}",
                'team': team_abbr,
                'team_full_name': team_name,
                'role': 'Batsman',
                'matches': random.randint(50, 150),
                'runs': random.randint(2000, 5000),
                'avg': round(random.uniform(25, 35), 2),
                'sr': round(random.uniform(125, 145), 2),
                'hundreds': random.randint(0, 5),
                'fifties': random.randint(10, 30),
                'fours': random.randint(200, 500),
                'sixes': random.randint(100, 250),
            })

            players.append({
                'player_id': f"{team_abbr}_BOWLER",
                'name': f"Star Bowler {team_abbr}",
                'team': team_abbr,
                'team_full_name': team_name,
                'role': 'Bowler',
                'matches': random.randint(50, 120),
                'wickets': random.randint(80, 180),
                'avg': round(random.uniform(20, 30), 2),
                'economy': round(random.uniform(7.0, 9.0), 2),
                'best_bowling': f"{random.randint(4, 6)}/{random.randint(20, 40)}",
            })

            players.append({
                'player_id': f"{team_abbr}_AR",
                'name': f"All-rounder {team_abbr}",
                'team': team_abbr,
                'team_full_name': team_name,
                'role': 'All-rounder',
                'matches': random.randint(40, 100),
                'runs': random.randint(1000, 2500),
                'avg': round(random.uniform(22, 30), 2),
                'sr': round(random.uniform(130, 150), 2),
                'wickets': random.randint(40, 100),
                'economy': round(random.uniform(7.5, 8.5), 2),
            })

        df = pd.DataFrame(players)
        logger.info(f"Generated {len(df)} player profiles")
        return df

    def generate_venue_stats(self, matches_df: pd.DataFrame) -> pd.DataFrame:
        """Generate venue statistics.

        Args:
            matches_df: Match DataFrame

        Returns:
            Venue stats DataFrame
        """
        venue_data = []

        for venue, stats in self.venues.items():
            venue_matches = matches_df[matches_df['venue'] == venue]

            if len(venue_matches) > 0:
                avg_score = venue_matches['total_runs'].mean() / 2
                highest_score = venue_matches[['team1_runs', 'team2_runs']].max().max()
                lowest_score = venue_matches[['team1_runs', 'team2_runs']].min().min()

                venue_data.append({
                    'venue': venue,
                    'city': venue.split(',')[0].strip() if ',' in venue else '',
                    'matches': len(venue_matches),
                    'avg_total_runs': round(avg_score * 2, 2),
                    'avg_first_innings_score': round(venue_matches['team1_runs'].mean(), 2),
                    'avg_second_innings_score': round(venue_matches['team2_runs'].mean(), 2),
                    'highest_score': int(highest_score),
                    'lowest_score': int(lowest_score),
                    'avg_wickets': round(
                        (venue_matches['team1_wickets'].mean() + venue_matches['team2_wickets'].mean()) / 2, 2
                    ),
                    'pitch_type': 'batting' if stats.get('batting') else ('bowling' if stats.get('bowling') else 'balanced'),
                    'ground_size': 'large' if 'Mumbai' in venue or 'Bangalore' in venue else 'medium',
                })
            else:
                # Use default stats
                venue_data.append({
                    'venue': venue,
                    'city': venue.split(',')[0].strip() if ',' in venue else '',
                    'matches': 0,
                    'avg_total_runs': stats['avg'] * 2,
                    'avg_first_innings_score': stats['avg'],
                    'avg_second_innings_score': stats['avg'],
                    'highest_score': stats['avg'] + 30,
                    'lowest_score': stats['avg'] - 30,
                    'avg_wickets': 6.0,
                    'pitch_type': 'batting' if stats.get('batting') else ('bowling' if stats.get('bowling') else 'balanced'),
                    'ground_size': 'large' if 'Mumbai' in venue or 'Bangalore' in venue else 'medium',
                })

        df = pd.DataFrame(venue_data)
        logger.info(f"Generated stats for {len(df)} venues")
        return df

    def run_full_generation(self, matches_per_season: int = 60) -> Dict[str, pd.DataFrame]:
        """Run complete data generation.

        Args:
            matches_per_season: Matches per season to generate

        Returns:
            Dictionary with all generated DataFrames
        """
        logger.info("="*70)
        logger.info("IPL HISTORICAL DATA GENERATOR")
        logger.info("="*70)

        # Generate matches
        logger.info(f"\n📊 Generating {matches_per_season} matches per season...")
        matches_df = self.generate_matches(matches_per_season)
        matches_df.to_csv(self.output_dir / "ipl_matches_historical.csv", index=False)
        logger.info(f"✓ Saved {len(matches_df)} matches")

        # Generate player stats
        logger.info("\n👤 Generating player statistics...")
        players_df = self.generate_player_stats(matches_df)
        players_df.to_csv(self.output_dir / "ipl_players_historical.csv", index=False)
        logger.info(f"✓ Saved {len(players_df)} player profiles")

        # Generate venue stats
        logger.info("\n🏟️  Generating venue statistics...")
        venues_df = self.generate_venue_stats(matches_df)
        venues_df.to_csv(self.output_dir / "ipl_venues_historical.csv", index=False)
        logger.info(f"✓ Saved {len(venues_df)} venue profiles")

        # Create training dataset
        logger.info("\n🎓 Creating training dataset...")
        training_df = matches_df[[
            'season', 'team1', 'team2', 'venue', 'team1_runs', 'team2_runs',
            'team1_wickets', 'team2_wickets', 'winner', 'total_runs'
        ]].copy()
        training_df.to_csv(self.output_dir / "ipl_training_data.csv", index=False)
        logger.info(f"✓ Created training dataset: {len(training_df)} samples")

        # Print summary
        logger.info("\n" + "="*70)
        logger.info("GENERATION SUMMARY")
        logger.info("="*70)
        logger.info(f"✓ Matches: {len(matches_df)} across {len(self.seasons)} seasons")
        logger.info(f"✓ Players: {len(players_df)} profiles")
        logger.info(f"✓ Venues: {len(venues_df)} stadiums")
        logger.info(f"✓ Training samples: {len(training_df)}")
        logger.info(f"\nAll data saved to: {self.output_dir.absolute()}")
        logger.info("="*70)

        return {
            'matches': matches_df,
            'players': players_df,
            'venues': venues_df,
            'training': training_df
        }


def main():
    """Main generation function."""
    from loguru import logger
    import sys

    logger.remove()
    logger.add(
        sys.stdout,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO"
    )

    generator = IPLHistoricalDataGenerator()

    # Generate 5 seasons of data for testing
    data = generator.run_full_generation(matches_per_season=50)

    # Display sample matches
    logger.info("\n📋 Sample Generated Matches:")
    print(data['matches'][['season', 'team1', 'team2', 'team1_runs', 'team2_runs', 'winner']].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
