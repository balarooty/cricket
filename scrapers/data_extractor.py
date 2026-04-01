"""
Enhanced cricket data scraper with better parsing for crex.com
Uses webReader API to fetch content and extract structured data
"""

import json
import re
import time
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from loguru import logger
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.mcp_web_reader import webReader


class CrexDataExtractor:
    """Extract cricket data from crex.com using webReader."""

    def __init__(self, output_dir: str = "data/raw/scraped"):
        """Initialize extractor.

        Args:
            output_dir: Directory to save scraped data
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.base_url = "https://crex.com"
        logger.info("CrexDataExtractor initialized")

    def extract_matches_from_homepage(self) -> List[Dict[str, Any]]:
        """Extract matches from crex.com homepage.

        Returns:
            List of match data dictionaries
        """
        logger.info("Extracting matches from crex.com homepage")

        try:
            # Fetch homepage content
            result = webReader(url=self.base_url, return_format="markdown")

            if not result or len(result) == 0:
                logger.error("No content received from crex.com")
                return []

            content = result[0].get('text', {})
            markdown_content = content.get('content', '')

            # Parse matches from markdown
            matches = self._parse_matches_from_markdown(markdown_content)

            logger.info(f"Extracted {len(matches)} matches")
            return matches

        except Exception as e:
            logger.error(f"Error extracting matches: {e}")
            return []

    def _parse_matches_from_markdown(self, content: str) -> List[Dict[str, Any]]:
        """Parse matches from markdown content.

        Args:
            content: Markdown content from webReader

        Returns:
            List of match dictionaries
        """
        matches = []

        # Split by match indicators (### or match patterns)
        sections = content.split('###')

        for section in sections:
            try:
                match_data = self._parse_match_section(section)
                if match_data:
                    matches.append(match_data)
            except Exception as e:
                logger.debug(f"Error parsing section: {e}")
                continue

        return matches

    def _parse_match_section(self, section: str) -> Optional[Dict[str, Any]]:
        """Parse a single match section.

        Args:
            section: Match section text

        Returns:
            Match dictionary or None
        """
        lines = [line.strip() for line in section.strip().split('\n') if line.strip()]

        if len(lines) < 2:
            return None

        # Extract match title (first line)
        title_line = lines[0]

        # Extract venue and match number
        venue, match_number, match_format = self._parse_match_title(title_line)

        # Extract teams and scores
        teams_data = self._parse_teams_and_scores(lines[1:])

        if not teams_data:
            return None

        return {
            'match_title': title_line,
            'venue': venue,
            'match_number': match_number,
            'format': match_format,
            'team1': teams_data.get('team1'),
            'team2': teams_data.get('team2'),
            'team1_score': teams_data.get('team1_score'),
            'team2_score': teams_data.get('team2_score'),
            'team1_overs': teams_data.get('team1_overs'),
            'team2_overs': teams_data.get('team2_overs'),
            'status': teams_data.get('status', 'Scheduled'),
            'winner': teams_data.get('winner'),
            'scraped_at': datetime.now().isoformat(),
            'scraped_source': 'crex.com'
        }

    def _parse_match_title(self, title: str) -> tuple:
        """Parse match title for venue, number, and format.

        Args:
            title: Match title string

        Returns:
            Tuple of (venue, match_number, format)
        """
        # Extract venue (usually after comma)
        venue_match = re.search(r',\s*([^,]+?)(?:,\s*|$)', title)
        venue = venue_match.group(1).strip() if venue_match else "Unknown"

        # Extract match number (e.g., "18th T20")
        number_match = re.search(r'(\d+)(?:st|nd|rd|th)\s*(T20|ODI|TEST)', title, re.IGNORECASE)
        if number_match:
            match_number = number_match.group(1)
            match_format = number_match.group(2).upper()
        else:
            match_number = None
            # Try to find format anywhere
            format_match = re.search(r'(T20|ODI|TEST)', title, re.IGNORECASE)
            match_format = format_match.group(1).upper() if format_match else "Unknown"

        return venue, match_number, match_format

    def _parse_teams_and_scores(self, lines: List[str]) -> Optional[Dict[str, Any]]:
        """Parse team names and scores.

        Args:
            lines: List of text lines

        Returns:
            Dictionary with team and score info
        """
        result = {
            'team1': None,
            'team2': None,
            'team1_score': None,
            'team2_score': None,
            'team1_overs': None,
            'team2_overs': None,
            'status': 'Scheduled',
            'winner': None
        }

        # Look for team lines (usually with flags/scores)
        team_lines = []
        for line in lines:
            # Skip non-team lines
            if any(skip in line.lower() for skip in ['advertisement', 'won by', 'runs needed', 'wickets']):
                # Extract winner info
                if 'won by' in line.lower():
                    result['status'] = 'Finished'
                    winner_match = re.search(r'(.+?)\s+won by', line, re.IGNORECASE)
                    if winner_match:
                        winner = winner_match.group(1).strip()
                        result['winner'] = winner
                    # Extract margin
                    margin_match = re.search(r'won by\s+(\d+)\s+(runs|wickets)', line, re.IGNORECASE)
                    if margin_match:
                        result['win_margin'] = f"{margin_match.group(1)} {margin_match.group(2)}"
                continue

            team_lines.append(line)

        # Parse team lines (typically 2 lines per match)
        for i, line in enumerate(team_lines[:2]):  # Take first 2 team lines
            # Extract team name and score
            # Pattern: "TEAM 123/5 (20.0)" or "TEAM 123-5 20.0"
            score_pattern = r'([A-Z][A-Za-z\s]+?)\s+(\d+)[/-](\d*)\s*(?:\((\d+\.?\d*)\)|(\d+\.?\d*))?'

            match = re.search(score_pattern, line)
            if match:
                team = match.group(1).strip()
                runs = match.group(2)
                wickets = match.group(3) if match.group(3) else '0'
                overs = match.group(4) if match.group(4) else (match.group(5) if match.group(5) else '20.0')

                if i == 0:
                    result['team1'] = team
                    result['team1_score'] = f"{runs}/{wickets}"
                    result['team1_overs'] = overs
                else:
                    result['team2'] = team
                    result['team2_score'] = f"{runs}/{wickets}"
                    result['team2_overs'] = overs

        # If no scores found, try simpler pattern
        if not result['team1']:
            for i, line in enumerate(team_lines[:2]):
                # Just extract team name
                team_match = re.search(r'([A-Z][A-Z\s]+?)(?:\s+\d|$)', line)
                if team_match:
                    team = team_match.group(1).strip()
                    if i == 0:
                        result['team1'] = team
                    else:
                        result['team2'] = team

        # Only return if we found at least one team
        if result['team1'] or result['team2']:
            return result

        return None

    def save_matches_to_csv(self, matches: List[Dict[str, Any]], filename: str = "matches.csv"):
        """Save matches to CSV file.

        Args:
            matches: List of match dictionaries
            filename: Output filename
        """
        if not matches:
            logger.warning("No matches to save")
            return

        df = pd.DataFrame(matches)
        output_path = self.output_dir / filename

        # Create directory if needed
        output_path.parent.mkdir(parents=True, exist_ok=True)

        df.to_csv(output_path, index=False)
        logger.info(f"✓ Saved {len(matches)} matches to {output_path}")
        logger.info(f"  Columns: {list(df.columns)}")

    def create_player_dataset(self, matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Create player dataset from match data.

        Args:
            matches: List of match dictionaries

        Returns:
            List of player dictionaries
        """
        players = set()

        for match in matches:
            if match.get('team1'):
                players.add(match['team1'])
            if match.get('team2'):
                players.add(match['team2'])

        # Create basic player profiles
        player_data = []
        for player in sorted(players):
            player_data.append({
                'name': player,
                'team': player,  # For now, use name as team
                'role': 'Unknown',
                'matches_played': 0,
                'total_runs': 0,
                'batting_avg': 0,
                'strike_rate': 0,
                'fours': 0,
                'sixes': 0,
                'wickets': 0,
                'economy': 0,
                'scraped_at': datetime.now().isoformat(),
                'data_source': 'crex.com'
            })

        return player_data

    def save_players_to_csv(self, players: List[Dict[str, Any]], filename: str = "players.csv"):
        """Save players to CSV file.

        Args:
            players: List of player dictionaries
            filename: Output filename
        """
        if not players:
            logger.warning("No players to save")
            return

        df = pd.DataFrame(players)
        output_path = self.output_dir / filename

        df.to_csv(output_path, index=False)
        logger.info(f"✓ Saved {len(players)} players to {output_path}")

    def extract_venue_data(self, matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Extract venue information from matches.

        Args:
            matches: List of match dictionaries

        Returns:
            List of venue dictionaries
        """
        venues = {}

        for match in matches:
            venue = match.get('venue')
            if venue and venue != "Unknown":
                if venue not in venues:
                    venues[venue] = {
                        'name': venue,
                        'city': '',
                        'country': '',
                        'avg_total_runs': 0,
                        'avg_first_innings_runs': 0,
                        'avg_wickets': 0,
                        'avg_fours': 0,
                        'avg_sixes': 0,
                        'matches_count': 0,
                        'pitch_type': 'balanced',
                        'ground_size': 'medium',
                        'scraped_at': datetime.now().isoformat()
                    }
                venues[venue]['matches_count'] += 1

        return list(venues.values())

    def save_venues_to_csv(self, venues: List[Dict[str, Any]], filename: str = "venues.csv"):
        """Save venues to CSV file.

        Args:
            venues: List of venue dictionaries
            filename: Output filename
        """
        if not venues:
            logger.warning("No venues to save")
            return

        df = pd.DataFrame(venues)
        output_path = self.output_dir / filename

        df.to_csv(output_path, index=False)
        logger.info(f"✓ Saved {len(venues)} venues to {output_path}")

    def run_full_extraction(self):
        """Run complete extraction workflow.

        Extracts matches, players, and venues from crex.com
        """
        logger.info("="*60)
        logger.info("Starting crex.com data extraction")
        logger.info("="*60)

        # Extract matches
        logger.info("\n📊 Extracting match data...")
        matches = self.extract_matches_from_homepage()
        self.save_matches_to_csv(matches, "matches.csv")

        # Create and save player data
        logger.info("\n👤 Creating player dataset...")
        players = self.create_player_dataset(matches)
        self.save_players_to_csv(players, "players.csv")

        # Extract and save venue data
        logger.info("\n🏟️  Extracting venue data...")
        venues = self.extract_venue_data(matches)
        self.save_venues_to_csv(venues, "venues.csv")

        # Print summary
        logger.info("\n" + "="*60)
        logger.info("EXTRACTION SUMMARY")
        logger.info("="*60)
        logger.info(f"✓ Matches: {len(matches)}")
        logger.info(f"✓ Players: {len(players)}")
        logger.info(f"✓ Venues: {len(venues)}")
        logger.info(f"\nAll data saved to: {self.output_dir.absolute()}")
        logger.info("="*60)

        return matches, players, venues


def main():
    """Main extraction function."""
    # Setup logging
    logger.remove()
    logger.add(
        sys.stdout,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO"
    )
    logger.add(
        "logs/scraper.log",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
        level="DEBUG",
        rotation="10 MB"
    )

    # Initialize extractor
    extractor = CrexDataExtractor()

    # Run extraction
    matches, players, venues = extractor.run_full_extraction()

    # Display sample data
    if matches:
        logger.info("\n📋 Sample Match:")
        sample_match = matches[0]
        logger.info(f"  {sample_match.get('team1')} vs {sample_match.get('team2')}")
        logger.info(f"  Venue: {sample_match.get('venue')}")
        logger.info(f"  Format: {sample_match.get('format')}")
        if sample_match.get('team1_score'):
            logger.info(f"  Score: {sample_match.get('team1_score')} - {sample_match.get('team2_score')}")


if __name__ == "__main__":
    main()
