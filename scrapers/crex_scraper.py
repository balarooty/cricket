"""
Cricket data scraper for crex.com
Extracts match and player data and saves to CSV files
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import json
import time
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime
from loguru import logger
import re


class CrexScraper:
    """Scraper for crex.com cricket data."""

    def __init__(self, output_dir: str = "data/raw/scraped"):
        """Initialize scraper.

        Args:
            output_dir: Directory to save scraped data
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.base_url = "https://crex.com"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })

        logger.info("CrexScraper initialized")

    def scrape_matches(self, match_type: str = "all") -> List[Dict[str, Any]]:
        """Scrape match listings from homepage.

        Args:
            match_type: Type of matches ('live', 'upcoming', 'finished', 'all')

        Returns:
            List of match data dictionaries
        """
        logger.info(f"Scraping {match_type} matches from crex.com")

        try:
            response = self.session.get(self.base_url, timeout=30)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')

            matches = []

            # Find match cards - crex uses dynamic loading, so we'll parse what's available
            # Look for match containers
            match_elements = soup.find_all('div', class_=re.compile(r'match-card|match-item'))

            for element in match_elements:
                try:
                    match_data = self._parse_match_card(element)
                    if match_data:
                        matches.append(match_data)
                except Exception as e:
                    logger.warning(f"Error parsing match: {e}")
                    continue

            logger.info(f"Found {len(matches)} matches")
            return matches

        except Exception as e:
            logger.error(f"Error scraping matches: {e}")
            return []

    def _parse_match_card(self, element) -> Optional[Dict[str, Any]]:
        """Parse a match card element.

        Args:
            element: BeautifulSoup element

        Returns:
            Match data dictionary or None
        """
        try:
            # Extract teams
            teams = element.find_all('div', class_=re.compile(r'team|flag'))
            if len(teams) < 2:
                return None

            team1 = teams[0].get_text(strip=True) if teams else "Unknown"
            team2 = teams[1].get_text(strip=True) if len(teams) > 1 else "Unknown"

            # Extract scores
            scores = element.find_all('span', class_=re.compile(r'score|runs'))
            team1_score = scores[0].get_text(strip=True) if scores else ""
            team2_score = scores[1].get_text(strip=True) if len(scores) > 1 else ""

            # Extract venue
            venue_element = element.find('span', class_=re.compile(r'venue|stadium|ground'))
            venue = venue_element.get_text(strip=True) if venue_element else "Unknown"

            # Extract match format and number
            title_element = element.find('div', class_=re.compile(r'title|format'))
            match_info = title_element.get_text(strip=True) if title_element else ""
            match_format = self._extract_format(match_info)
            match_number = self._extract_match_number(match_info)

            # Extract match status/result
            status_element = element.find('div', class_=re.compile(r'status|result'))
            status = status_element.get_text(strip=True) if status_element else "Scheduled"

            # Extract match link
            link_element = element.find('a', href=True)
            match_link = link_element['href'] if link_element else ""
            full_link = f"{self.base_url}{match_link}" if match_link else ""

            return {
                'team1': team1,
                'team2': team2,
                'team1_score': team1_score,
                'team2_score': team2_score,
                'venue': venue,
                'format': match_format,
                'match_number': match_number,
                'status': status,
                'match_link': full_link,
                'scraped_at': datetime.now().isoformat()
            }

        except Exception as e:
            logger.warning(f"Error parsing match card: {e}")
            return None

    def _extract_format(self, text: str) -> str:
        """Extract match format from text.

        Args:
            text: Text containing format info

        Returns:
            Format string (T20, ODI, TEST, etc.)
        """
        if 'T20' in text.upper():
            return 'T20'
        elif 'ODI' in text.upper():
            return 'ODI'
        elif 'TEST' in text.upper() or 'TEST' in text:
            return 'TEST'
        else:
            return 'Unknown'

    def _extract_match_number(self, text: str) -> Optional[str]:
        """Extract match number from text.

        Args:
            text: Text containing match number

        Returns:
            Match number string or None
        """
        match = re.search(r'(\d+)(?:st|nd|rd|th)?\s*(?:T20|ODI|TEST)', text, re.IGNORECASE)
        return match.group(1) if match else None

    def scrape_match_details(self, match_url: str) -> Optional[Dict[str, Any]]:
        """Scrape detailed match data from match page.

        Args:
            match_url: Full URL of match page

        Returns:
            Detailed match data dictionary or None
        """
        logger.info(f"Scraping match details from {match_url}")

        try:
            response = self.session.get(match_url, timeout=30)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')

            match_data = {
                'url': match_url,
                'teams': [],
                'players': {},
                'scorecard': {},
                'toss': None,
                'venue_details': {},
            }

            # Extract toss info
            toss_element = soup.find(text=re.compile(r'Toss|won the toss'))
            if toss_element:
                match_data['toss'] = toss_element.strip()

            # Extract players from both teams
            team_elements = soup.find_all('div', class_=re.compile(r'team|playing-eleven'))
            for team_elem in team_elements:
                team_name = team_elem.find('h3', 'h4')
                if team_name:
                    team = team_name.get_text(strip=True)
                    player_elements = team_elem.find_all('div', class_=re.compile(r'player'))
                    players = [p.get_text(strip=True) for p in player_elements]
                    match_data['players'][team] = players
                    match_data['teams'].append(team)

            # Extract scorecard
            scorecard_tables = soup.find_all('table', class_=re.compile(r'scorecard|innings'))
            for i, table in enumerate(scorecard_tables):
                innings_data = self._parse_scorecard_table(table)
                match_data['scorecard'][f'innings_{i+1}'] = innings_data

            return match_data

        except Exception as e:
            logger.error(f"Error scraping match details: {e}")
            return None

    def _parse_scorecard_table(self, table) -> Dict[str, Any]:
        """Parse scorecard table.

        Args:
            table: BeautifulSoup table element

        Returns:
            Scorecard data dictionary
        """
        rows = table.find_all('tr')
        batting_data = []

        for row in rows[1:]:  # Skip header
            cols = row.find_all('td')
            if len(cols) >= 6:
                batting_data.append({
                    'batsman': cols[0].get_text(strip=True),
                    'runs': cols[1].get_text(strip=True),
                    'balls': cols[2].get_text(strip=True),
                    'fours': cols[3].get_text(strip=True),
                    'sixes': cols[4].get_text(strip=True),
                    'sr': cols[5].get_text(strip=True) if len(cols) > 5 else '',
                })

        return {'batting': batting_data}

    def scrape_player_stats(self, player_url: str) -> Optional[Dict[str, Any]]:
        """Scrape player statistics.

        Args:
            player_url: URL of player profile

        Returns:
            Player stats dictionary or None
        """
        logger.info(f"Scraping player stats from {player_url}")

        try:
            response = self.session.get(player_url, timeout=30)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')

            player_data = {
                'name': '',
                'role': '',
                'batting_stats': {},
                'bowling_stats': {},
                'recent_form': [],
            }

            # Extract name
            name_element = soup.find('h1', class_=re.compile(r'name|title'))
            if name_element:
                player_data['name'] = name_element.get_text(strip=True)

            # Extract role
            role_element = soup.find(text=re.compile(r'Batsman|Bowler|All-rounder|Wicket-keeper'))
            if role_element:
                player_data['role'] = role_element.strip()

            # Extract batting stats
            batting_stats = self._extract_stats_table(soup, 'batting')
            player_data['batting_stats'] = batting_stats

            # Extract bowling stats
            bowling_stats = self._extract_stats_table(soup, 'bowling')
            player_data['bowling_stats'] = bowling_stats

            return player_data

        except Exception as e:
            logger.error(f"Error scraping player stats: {e}")
            return None

    def _extract_stats_table(self, soup: BeautifulSoup, stat_type: str) -> Dict[str, Any]:
        """Extract statistics table.

        Args:
            soup: BeautifulSoup object
            stat_type: Type of stats ('batting' or 'bowling')

        Returns:
            Stats dictionary
        """
        stats = {}

        # Find stats table
        table = soup.find('table', class_=re.compile(stat_type, re.IGNORECASE))
        if table:
            rows = table.find_all('tr')
            for row in rows:
                cols = row.find_all(['th', 'td'])
                if len(cols) == 2:
                    key = cols[0].get_text(strip=True).lower()
                    value = cols[1].get_text(strip=True)
                    stats[key] = value

        return stats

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
        df.to_csv(output_path, index=False)
        logger.info(f"Saved {len(matches)} matches to {output_path}")

    def save_players_to_csv(self, players: List[Dict[str, Any]], filename: str = "players.csv"):
        """Save players to CSV file.

        Args:
            players: List of player dictionaries
            filename: Output filename
        """
        if not players:
            logger.warning("No players to save")
            return

        # Flatten nested dicts
        flattened_players = []
        for player in players:
            flat_player = {
                'name': player.get('name', ''),
                'role': player.get('role', ''),
            }

            # Add batting stats
            batting_stats = player.get('batting_stats', {})
            for key, value in batting_stats.items():
                flat_player[f'batting_{key}'] = value

            # Add bowling stats
            bowling_stats = player.get('bowling_stats', {})
            for key, value in bowling_stats.items():
                flat_player[f'bowling_{key}'] = value

            flattened_players.append(flat_player)

        df = pd.DataFrame(flattened_players)
        output_path = self.output_dir / filename
        df.to_csv(output_path, index=False)
        logger.info(f"Saved {len(players)} players to {output_path}")

    def scrape_series_matches(self, series_url: str) -> List[Dict[str, Any]]:
        """Scrape all matches from a series.

        Args:
            series_url: URL of series page

        Returns:
            List of match dictionaries
        """
        logger.info(f"Scraping series from {series_url}")

        try:
            response = self.session.get(series_url, timeout=30)
            response.raise_for_status()
            soup = BeautifulSoup(response.content, 'html.parser')

            matches = []
            match_links = soup.find_all('a', href=re.compile(r'/match/'))

            for link in match_links:
                match_url = f"{self.base_url}{link['href']}"
                match_data = self.scrape_match_details(match_url)
                if match_data:
                    matches.append(match_data)

                # Be respectful with requests
                time.sleep(1)

            return matches

        except Exception as e:
            logger.error(f"Error scraping series: {e}")
            return []

    def run_full_scrape(self):
        """Run full scraping workflow.

        Scrapes matches and saves to CSV files.
        """
        logger.info("Starting full scrape workflow")

        # Scrape matches from homepage
        matches = self.scrape_matches()
        self.save_matches_to_csv(matches, "matches.csv")

        # Scrape detailed match data for each match
        detailed_matches = []
        for match in matches:
            if match.get('match_link'):
                time.sleep(2)  # Be respectful
                details = self.scrape_match_details(match['match_link'])
                if details:
                    detailed_matches.append(details)

        # Save detailed matches
        if detailed_matches:
            self.save_matches_to_csv(detailed_matches, "matches_detailed.csv")

        logger.info("Full scrape completed")


def main():
    """Main scraping function."""
    # Setup logging
    logger.add("logs/scraper.log", rotation="10 MB")

    # Initialize scraper
    scraper = CrexScraper()

    # Run scrape
    scraper.run_full_scrape()


if __name__ == "__main__":
    main()
