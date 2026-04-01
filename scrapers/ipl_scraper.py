"""
IPL (Indian Premier League) Data Scraper for crex.com
Extracts comprehensive IPL data including all seasons, matches, and player statistics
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


class IPLScraper:
    """Scraper for IPL data from crex.com."""

    def __init__(self, output_dir: str = "data/raw/ipl"):
        """Initialize IPL scraper.

        Args:
            output_dir: Directory to save IPL data
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.base_url = "https://crex.com"
        self.teams = self._get_ipl_teams()
        logger.info("IPLScraper initialized")

    def _get_ipl_teams(self) -> Dict[str, str]:
        """Get IPL team names and abbreviations.

        Returns:
            Dictionary of team abbreviations to full names
        """
        return {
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
            "RPS": "Rising Pune Supergiant",
            "DCG": "Deccan Chargers",
            "KXI": "Kochi Tuskers Kerala",
            "PW": "Pune Warriors",
            "GL": "Gujarat Lions",
            "RPS": "Rising Pune Supergiant",
        }

    def scrape_ipl_matches(self, seasons: Optional[List[int]] = None) -> List[Dict[str, Any]]:
        """Scrape IPL matches from crex.com.

        Args:
            seasons: List of seasons to scrape (e.g., [2023, 2024]). If None, scrapes all.

        Returns:
            List of IPL match dictionaries
        """
        logger.info("Scraping IPL matches from crex.com")

        # For now, we'll scrape from homepage and filter IPL matches
        # In production, you'd navigate to IPL-specific pages

        try:
            from utils.mcp_web_reader import webReader

            # Fetch IPL page or homepage
            ipl_url = f"{self.base_url}/fixtures/ipl"  # Hypothetical IPL fixtures page
            result = webReader(url=ipl_url, return_format="markdown")

            if not result or len(result) == 0:
                # Try homepage
                result = webReader(url=self.base_url, return_format="markdown")

            if not result or len(result) == 0:
                logger.error("Could not fetch crex.com")
                return []

            content = result[0].get('text', {})
            markdown_content = content.get('content', '')

            # Parse matches
            matches = self._parse_ipl_matches(markdown_content, seasons)

            logger.info(f"Found {len(matches)} IPL matches")
            return matches

        except Exception as e:
            logger.error(f"Error scraping IPL matches: {e}")
            return []

    def _parse_ipl_matches(
        self, content: str, seasons: Optional[List[int]] = None
    ) -> List[Dict[str, Any]]:
        """Parse IPL matches from content.

        Args:
            content: Markdown content
            seasons: Optional season filter

        Returns:
            List of IPL match dictionaries
        """
        matches = []

        # Split content into match blocks
        sections = content.split('###')

        for section in sections:
            try:
                match_data = self._parse_ipl_match_section(section, seasons)
                if match_data:
                    matches.append(match_data)
            except Exception as e:
                logger.debug(f"Error parsing section: {e}")
                continue

        return matches

    def _parse_ipl_match_section(
        self, section: str, seasons: Optional[List[int]] = None
    ) -> Optional[Dict[str, Any]]:
        """Parse a single IPL match section.

        Args:
            section: Match section text
            seasons: Optional season filter

        Returns:
            IPL match dictionary or None
        """
        lines = [line.strip() for line in section.strip().split('\n') if line.strip()]

        if len(lines) < 2:
            return None

        title_line = lines[0]

        # Check if this is an IPL match
        if not self._is_ipl_match(title_line):
            return None

        # Extract season
        season = self._extract_season(title_line)
        if seasons and season not in seasons:
            return None

        # Extract venue and match info
        venue, match_number, match_format = self._parse_match_title(title_line)

        # Extract teams and scores
        teams_data = self._parse_teams_and_scores(lines[1:])

        if not teams_data:
            return None

        return {
            'season': season,
            'match_number': match_number,
            'format': match_format,
            'tournament': 'IPL',
            'venue': venue,
            'team1': teams_data.get('team1'),
            'team2': teams_data.get('team2'),
            'team1_full_name': self._get_full_team_name(teams_data.get('team1')),
            'team2_full_name': self._get_full_team_name(teams_data.get('team2')),
            'team1_score': teams_data.get('team1_score'),
            'team2_score': teams_data.get('team2_score'),
            'team1_overs': teams_data.get('team1_overs'),
            'team2_overs': teams_data.get('team2_overs'),
            'status': teams_data.get('status', 'Scheduled'),
            'winner': teams_data.get('winner'),
            'win_margin': teams_data.get('win_margin'),
            'scraped_at': datetime.now().isoformat(),
            'data_source': 'crex.com'
        }

    def _is_ipl_match(self, text: str) -> bool:
        """Check if match is an IPL match.

        Args:
            text: Match title text

        Returns:
            True if IPL match
        """
        ipl_keywords = ['IPL', 'Indian Premier League']
        text_upper = text.upper()

        # Check for IPL keywords
        if any(keyword.upper() in text_upper for keyword in ipl_keywords):
            return True

        # Check for IPL team abbreviations
        for abbr in self.teams.keys():
            if abbr in text_upper:
                return True

        return False

    def _extract_season(self, text: str) -> Optional[int]:
        """Extract IPL season from text.

        Args:
            text: Match title text

        Returns:
            Season year or None
        """
        # Look for year patterns
        year_match = re.search(r'\b(20\d{2})\b', text)
        if year_match:
            return int(year_match.group(1))

        # Try to extract from IPL year pattern
        ipl_year_match = re.search(r'IPL\s*(\d{4})', text, re.IGNORECASE)
        if ipl_year_match:
            return int(ipl_year_match.group(1))

        return None

    def _parse_match_title(self, title: str) -> tuple:
        """Parse match title for venue and info.

        Args:
            title: Title string

        Returns:
            Tuple of (venue, match_number, format)
        """
        # Extract venue
        venue_match = re.search(r',\s*([^,]+?)(?:,\s*|$)', title)
        venue = venue_match.group(1).strip() if venue_match else "Unknown"

        # Extract match number
        number_match = re.search(r'(\d+)(?:st|nd|rd|th)', title)
        match_number = number_match.group(1) if number_match else None

        return venue, match_number, "T20"  # IPL is always T20

    def _parse_teams_and_scores(self, lines: List[str]) -> Optional[Dict[str, Any]]:
        """Parse team data from lines.

        Args:
            lines: List of text lines

        Returns:
            Dictionary with team data
        """
        result = {}

        # Find team lines
        team_lines = [l for l in lines if self._is_team_line(l)]

        if len(team_lines) >= 2:
            result['team1'] = self._extract_team_name(team_lines[0])
            result['team2'] = self._extract_team_name(team_lines[1])
            result['team1_score'], result['team1_overs'] = self._extract_score(team_lines[0])
            result['team2_score'], result['team2_overs'] = self._extract_score(team_lines[1])

        # Find result line
        result_lines = [l for l in lines if self._is_result_line(l)]
        if result_lines:
            result['status'] = 'Finished'
            result['result'] = result_lines[0]
            winner = self._extract_winner(result_lines[0])
            if winner:
                result['winner'] = winner
            margin = self._extract_margin(result_lines[0])
            if margin:
                result['win_margin'] = margin
        else:
            result['status'] = 'Scheduled'
            result['result'] = None
            result['winner'] = None
            result['win_margin'] = None

        return result if result.get('team1') else None

    def _is_team_line(self, line: str) -> bool:
        """Check if line is a team line.

        Args:
            line: Text line

        Returns:
            True if team line
        """
        # Check for team abbreviations
        line_upper = line.upper()
        for abbr in self.teams.keys():
            if abbr in line_upper:
                return True

        # Check for uppercase team names
        return bool(re.search(r'[A-Z]{2,}', line)) and not any(
            skip in line.lower() for skip in ['advertisement', 'won by', 'runs needed']
        )

    def _is_result_line(self, line: str) -> bool:
        """Check if line is a result line.

        Args:
            line: Text line

        Returns:
            True if result line
        """
        return any(
            phrase in line.lower()
            for phrase in ['won by', 'runs', 'wickets', 'need']
        )

    def _extract_team_name(self, line: str) -> Optional[str]:
        """Extract team name from line.

        Args:
            line: Text line

        Returns:
            Team abbreviation or None
        """
        # Check for IPL team abbreviations
        line_upper = line.upper()
        for abbr in self.teams.keys():
            if abbr in line_upper:
                return abbr

        # Extract uppercase team name
        match = re.search(r'([A-Z]{2,})', line)
        return match.group(1).strip() if match else None

    def _extract_score(self, line: str) -> tuple:
        """Extract score and overs from line.

        Args:
            line: Text line

        Returns:
            Tuple of (score, overs)
        """
        score_pattern = r'(\d+)[/-](\d*)\s*(?:\((\d+\.?\d*)\)|(\d+\.?\d*))?'

        match = re.search(score_pattern, line)
        if match:
            runs = match.group(1)
            wickets = match.group(2) if match.group(2) else '0'
            overs = match.group(3) if match.group(3) else (match.group(4) if match.group(4) else '20.0')
            return f"{runs}/{wickets}", overs

        return None, None

    def _extract_winner(self, result_line: str) -> Optional[str]:
        """Extract winner from result line.

        Args:
            result_line: Result text

        Returns:
            Winner abbreviation or None
        """
        match = re.search(r'([A-Z]{2,})\s+won by', result_line)
        if match:
            winner = match.group(1)
            # Validate it's an IPL team
            if winner in self.teams:
                return winner
        return None

    def _extract_margin(self, result_line: str) -> Optional[str]:
        """Extract win margin from result line.

        Args:
            result_line: Result text

        Returns:
            Margin string or None
        """
        match = re.search(r'won by\s+(\d+)\s+(runs|wickets)', result_line, re.IGNORECASE)
        if match:
            return f"{match.group(1)} {match.group(2)}"
        return None

    def _get_full_team_name(self, abbr: Optional[str]) -> Optional[str]:
        """Get full team name from abbreviation.

        Args:
            abbr: Team abbreviation

        Returns:
            Full team name or None
        """
        if not abbr:
            return None
        return self.teams.get(abbr.upper(), abbr)

    def save_ipl_matches(self, matches: List[Dict[str, Any]], filename: str = "ipl_matches.csv"):
        """Save IPL matches to CSV.

        Args:
            matches: List of match dictionaries
            filename: Output filename
        """
        if not matches:
            logger.warning("No IPL matches to save")
            return

        df = pd.DataFrame(matches)

        # Sort by season and match number
        if 'season' in df.columns:
            df = df.sort_values(['season', 'match_number'])

        output_path = self.output_dir / filename
        df.to_csv(output_path, index=False)

        logger.info(f"✓ Saved {len(matches)} IPL matches to {output_path}")

        # Print summary
        if 'season' in df.columns:
            seasons = df['season'].unique()
            logger.info(f"  Seasons: {sorted(seasons)}")
        if 'team1' in df.columns:
            teams = set(df['team1'].tolist() + df['team2'].tolist())
            logger.info(f"  Teams: {len(teams)}")

    def create_ipl_player_dataset(self, matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Create IPL player dataset from matches.

        Args:
            matches: List of match dictionaries

        Returns:
            List of player dictionaries
        """
        players = {}

        for match in matches:
            for team_key in ['team1', 'team2']:
                team_abbr = match.get(team_key)
                team_full = match.get(f'{team_key}_full_name')

                if team_abbr and team_abbr not in players:
                    players[team_abbr] = {
                        'team_abbr': team_abbr,
                        'team_full_name': team_full,
                        'matches': 0,
                        'wins': 0,
                        'losses': 0,
                        'total_runs_scored': 0,
                        'total_runs_conceded': 0,
                        'total_wickets_taken': 0,
                        'total_wickets_lost': 0,
                    }

                # Update team stats
                if team_abbr in players:
                    players[team_abbr]['matches'] += 1

                    # Update wins/losses
                    winner = match.get('winner')
                    if winner == team_abbr:
                        players[team_abbr]['wins'] += 1
                    elif winner and match.get('status') == 'Finished':
                        players[team_abbr]['losses'] += 1

        return list(players.values())

    def save_ipl_players(self, players: List[Dict[str, Any]], filename: str = "ipl_teams.csv"):
        """Save IPL team/player data to CSV.

        Args:
            players: List of player dictionaries
            filename: Output filename
        """
        if not players:
            logger.warning("No IPL teams to save")
            return

        df = pd.DataFrame(players)
        output_path = self.output_dir / filename
        df.to_csv(output_path, index=False)

        logger.info(f"✓ Saved {len(players)} IPL teams to {output_path}")

    def create_ipl_venue_stats(self, matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Create IPL venue statistics.

        Args:
            matches: List of match dictionaries

        Returns:
            List of venue dictionaries
        """
        venues = {}

        for match in matches:
            venue = match.get('venue')
            if not venue or venue == "Unknown":
                continue

            if venue not in venues:
                venues[venue] = {
                    'venue': venue,
                    'city': '',
                    'matches': 0,
                    'total_runs': 0,
                    'total_wickets': 0,
                    'avg_first_innings_score': 0,
                    'avg_second_innings_score': 0,
                    'highest_total': 0,
                    'lowest_total': 999,
                }

            venues[venue]['matches'] += 1

            # Add runs
            if match.get('team1_score'):
                try:
                    t1_runs = int(match['team1_score'].split('/')[0])
                    venues[venue]['total_runs'] += t1_runs
                    venues[venue]['highest_total'] = max(venues[venue]['highest_total'], t1_runs)
                    venues[venue]['lowest_total'] = min(venues[venue]['lowest_total'], t1_runs)
                except (ValueError, IndexError):
                    pass

            if match.get('team2_score'):
                try:
                    t2_runs = int(match['team2_score'].split('/')[0])
                    venues[venue]['total_runs'] += t2_runs
                    venues[venue]['highest_total'] = max(venues[venue]['highest_total'], t2_runs)
                    venues[venue]['lowest_total'] = min(venues[venue]['lowest_total'], t2_runs)
                except (ValueError, IndexError):
                    pass

        # Calculate averages
        for venue_data in venues.values():
            if venue_data['matches'] > 0:
                venue_data['avg_score'] = round(venue_data['total_runs'] / (venue_data['matches'] * 2), 2)
            if venue_data['lowest_total'] == 999:
                venue_data['lowest_total'] = 0

        return list(venues.values())

    def save_ipl_venues(self, venues: List[Dict[str, Any]], filename: str = "ipl_venues.csv"):
        """Save IPL venue data to CSV.

        Args:
            venues: List of venue dictionaries
            filename: Output filename
        """
        if not venues:
            logger.warning("No IPL venues to save")
            return

        df = pd.DataFrame(venues)
        output_path = self.output_dir / filename
        df.to_csv(output_path, index=False)

        logger.info(f"✓ Saved {len(venues)} IPL venues to {output_path}")

    def create_ipl_training_dataset(self, matches: List[Dict[str, Any]]) -> pd.DataFrame:
        """Create IPL training dataset.

        Args:
            matches: List of match dictionaries

        Returns:
            Training DataFrame
        """
        training_data = []

        for match in matches:
            # Skip matches without scores
            if not match.get('team1_score') or not match.get('team2_score'):
                continue

            try:
                t1_runs = int(match['team1_score'].split('/')[0])
                t1_wickets = match['team1_score'].split('/')[1] if '/' in match['team1_score'] else '0'
                t2_runs = int(match['team2_score'].split('/')[0])
                t2_wickets = match['team2_score'].split('/')[1] if '/' in match['team2_score'] else '0'

                row = {
                    'season': match.get('season'),
                    'match_number': match.get('match_number'),
                    'team1': match.get('team1'),
                    'team2': match.get('team2'),
                    'venue': match.get('venue'),
                    'format': 'T20',
                    'team1_runs': t1_runs,
                    'team1_wickets': int(t1_wickets) if t1_wickets.isdigit() else 0,
                    'team2_runs': t2_runs,
                    'team2_wickets': int(t2_wickets) if t2_wickets.isdigit() else 0,
                    'total_runs': t1_runs + t2_runs,
                    'winner': match.get('winner'),
                    'win_margin': match.get('win_margin'),
                    'team1_overs': match.get('team1_overs'),
                    'team2_overs': match.get('team2_overs'),
                }

                training_data.append(row)
            except (ValueError, AttributeError) as e:
                logger.debug(f"Skipping match due to parsing error: {e}")
                continue

        return pd.DataFrame(training_data)

    def run_full_ipl_scrape(self, seasons: Optional[List[int]] = None) -> Dict[str, Any]:
        """Run complete IPL scraping workflow.

        Args:
            seasons: Optional list of seasons to scrape

        Returns:
            Dictionary with all scraped data
        """
        logger.info("="*70)
        logger.info("IPL DATA SCRAPER - crex.com")
        logger.info("="*70)

        # Scrape matches
        logger.info("\n📊 Scraping IPL matches...")
        matches = self.scrape_ipl_matches(seasons)
        self.save_ipl_matches(matches, "ipl_matches.csv")

        # Create team data
        logger.info("\n🏏 Creating IPL team dataset...")
        teams = self.create_ipl_player_dataset(matches)
        self.save_ipl_players(teams, "ipl_teams.csv")

        # Create venue data
        logger.info("\n🏟️  Creating IPL venue statistics...")
        venues = self.create_ipl_venue_stats(matches)
        self.save_ipl_venues(venues, "ipl_venues.csv")

        # Create training dataset
        logger.info("\n🎓 Creating IPL training dataset...")
        training_df = self.create_ipl_training_dataset(matches)
        if not training_df.empty:
            training_path = self.output_dir / "ipl_training_data.csv"
            training_df.to_csv(training_path, index=False)
            logger.info(f"✓ Training dataset: {len(training_df)} samples")

        # Print summary
        logger.info("\n" + "="*70)
        logger.info("IPL SCRAPING SUMMARY")
        logger.info("="*70)
        logger.info(f"✓ Matches: {len(matches)}")
        logger.info(f"✓ Teams: {len(teams)}")
        logger.info(f"✓ Venues: {len(venues)}")
        if not training_df.empty:
            logger.info(f"✓ Training samples: {len(training_df)}")
        logger.info(f"\nAll data saved to: {self.output_dir.absolute()}")
        logger.info("="*70)

        return {
            'matches': matches,
            'teams': teams,
            'venues': venues,
            'training_data': training_df
        }


def main():
    """Main scraping function."""
    # Setup logging
    logger.remove()
    logger.add(
        sys.stdout,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO"
    )
    logger.add(
        "logs/ipl_scraper.log",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {message}",
        level="DEBUG",
        rotation="10 MB"
    )

    # Initialize scraper
    scraper = IPLScraper()

    # Scrape all IPL data
    data = scraper.run_full_ipl_scrape()

    # Display sample matches
    if data['matches']:
        logger.info("\n📋 Sample IPL Matches:")
        for i, match in enumerate(data['matches'][:5], 1):
            logger.info(f"\n  {i}. IPL {match.get('season', '')} - Match {match.get('match_number', '')}")
            logger.info(f"     {match.get('team1_full_name', match.get('team1'))} vs {match.get('team2_full_name', match.get('team2'))}")
            logger.info(f"     Venue: {match.get('venue')}")
            if match.get('team1_score'):
                logger.info(f"     Score: {match.get('team1_score')} - {match.get('team2_score')}")
            if match.get('winner'):
                logger.info(f"     Winner: {match.get('winner_full_name', match.get('winner'))} ({match.get('win_margin', '')})")


if __name__ == "__main__":
    main()
