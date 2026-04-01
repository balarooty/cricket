"""
Enhanced scraper runner for crex.com with better data extraction
Supports multiple scraping strategies and data enrichment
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


class AdvancedCrexScraper:
    """Advanced scraper with multiple extraction strategies."""

    def __init__(self, output_dir: str = "data/raw/scraped"):
        """Initialize scraper.

        Args:
            output_dir: Directory to save scraped data
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.base_url = "https://crex.com"
        logger.info("AdvancedCrexScraper initialized")

    def scrape_with_patterns(self, content: str) -> List[Dict[str, Any]]:
        """Scrape matches using regex patterns.

        Args:
            content: Text content from crex.com

        Returns:
            List of match dictionaries
        """
        matches = []

        # Pattern to match match blocks
        # Matches: "### Title, Venue\nTeam1 score\nTeam2 score\nResult"
        pattern = r'###\s*(.+?)\n+(.*?)(?=###|$)'

        match_blocks = re.findall(pattern, content, re.DOTALL)

        for title, body in match_blocks:
            match_data = self._parse_match_block(title.strip(), body.strip())
            if match_data:
                matches.append(match_data)

        return matches

    def _parse_match_block(self, title: str, body: str) -> Optional[Dict[str, Any]]:
        """Parse a match block.

        Args:
            title: Match title
            body: Match body content

        Returns:
            Match dictionary or None
        """
        # Parse title
        venue, match_number, match_format = self._parse_title(title)

        # Parse body for teams and scores
        lines = [l.strip() for l in body.split('\n') if l.strip()]

        teams_data = self._extract_teams_from_lines(lines)

        if not teams_data:
            return None

        return {
            'match_number': match_number,
            'format': match_format,
            'venue': venue,
            **teams_data,
            'scraped_at': datetime.now().isoformat(),
            'source': 'crex.com'
        }

    def _parse_title(self, title: str) -> tuple:
        """Parse match title.

        Args:
            title: Title string

        Returns:
            Tuple of (venue, match_number, format)
        """
        # Extract venue
        venue_parts = title.split(',')
        if len(venue_parts) > 1:
            venue = venue_parts[-1].strip()
        else:
            venue = "Unknown"

        # Extract match info
        number_match = re.search(r'(\d+)(?:st|nd|rd|th)', title)
        match_number = number_match.group(1) if number_match else None

        format_match = re.search(r'(T20|ODI|TEST)', title, re.IGNORECASE)
        match_format = format_match.group(1).upper() if format_match else "Unknown"

        return venue, match_number, match_format

    def _extract_teams_from_lines(self, lines: List[str]) -> Optional[Dict[str, Any]]:
        """Extract team data from lines.

        Args:
            lines: List of text lines

        Returns:
            Dictionary with team data
        """
        result = {}

        # Find team lines (usually have team names)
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
        else:
            result['status'] = 'Scheduled'
            result['result'] = None
            result['winner'] = None

        return result if result.get('team1') else None

    def _is_team_line(self, line: str) -> bool:
        """Check if line is a team line.

        Args:
            line: Text line

        Returns:
            True if team line
        """
        # Team lines usually have team names (uppercase words) and possibly scores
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
            Team name or None
        """
        # Extract uppercase team name
        match = re.search(r'([A-Z][A-Z\s]+?)(?:\s+\d+|!|$)', line)
        if match:
            return match.group(1).strip()
        return None

    def _extract_score(self, line: str) -> tuple:
        """Extract score and overs from line.

        Args:
            line: Text line

        Returns:
            Tuple of (score, overs)
        """
        # Pattern: "RUNS/WICKETS (OVERS)" or "RUNS-WICKETS OVERS"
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
            Winner name or None
        """
        match = re.search(r'(.+?)\s+won by', result_line, re.IGNORECASE)
        return match.group(1).strip() if match else None

    def enrich_match_data(self, matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Enrich match data with additional fields.

        Args:
            matches: List of match dictionaries

        Returns:
            Enriched match list
        """
        for match in matches:
            # Add date
            match['date'] = datetime.now().strftime('%Y-%m-%d')

            # Calculate total runs if scores available
            if match.get('team1_score') and match.get('team2_score'):
                try:
                    t1_runs = int(match['team1_score'].split('/')[0])
                    t2_runs = int(match['team2_score'].split('/')[0])
                    match['total_runs'] = t1_runs + t2_runs
                except (ValueError, IndexError, AttributeError):
                    match['total_runs'] = None

            # Add format category
            format_type = match.get('format', '').lower()
            if 't20' in format_type:
                match['format_category'] = 'T20'
                match['overs_per_innings'] = 20
            elif 'odi' in format_type:
                match['format_category'] = 'ODI'
                match['overs_per_innings'] = 50
            elif 'test' in format_type:
                match['format_category'] = 'TEST'
                match['overs_per_innings'] = None
            else:
                match['format_category'] = 'Unknown'
                match['overs_per_innings'] = None

        return matches

    def save_to_csv(self, data: List[Dict[str, Any]], filename: str):
        """Save data to CSV.

        Args:
            data: List of dictionaries
            filename: Output filename
        """
        if not data:
            logger.warning(f"No data to save for {filename}")
            return

        df = pd.DataFrame(data)
        output_path = self.output_dir / filename

        # Reorder columns for better readability
        if 'team1' in df.columns:
            priority_cols = ['match_number', 'format', 'team1', 'team2', 'venue', 'date', 'status']
            other_cols = [col for col in df.columns if col not in priority_cols]
            df = df[priority_cols + other_cols]

        df.to_csv(output_path, index=False)
        logger.info(f"✓ Saved {len(data)} records to {output_path}")

        # Print summary stats
        if 'team1' in df.columns:
            logger.info(f"  Teams found: {len(set(df['team1'].tolist() + df['team2'].tolist()))}")
        if 'venue' in df.columns:
            logger.info(f"  Venues found: {df['venue'].nunique()}")
        if 'format' in df.columns:
            logger.info(f"  Formats: {df['format'].value_counts().to_dict()}")

    def create_training_dataset(self, matches: List[Dict[str, Any]]) -> pd.DataFrame:
        """Create training dataset from scraped matches.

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

            # Extract features
            try:
                t1_runs = int(match['team1_score'].split('/')[0])
                t1_wickets = match['team1_score'].split('/')[1] if '/' in match['team1_score'] else '0'
                t2_runs = int(match['team2_score'].split('/')[0])
                t2_wickets = match['team2_score'].split('/')[1] if '/' in match['team2_score'] else '0'

                row = {
                    'team1': match.get('team1'),
                    'team2': match.get('team2'),
                    'venue': match.get('venue'),
                    'format': match.get('format'),
                    'team1_runs': t1_runs,
                    'team1_wickets': int(t1_wickets) if t1_wickets.isdigit() else 0,
                    'team2_runs': t2_runs,
                    'team2_wickets': int(t2_wickets) if t2_wickets.isdigit() else 0,
                    'total_runs': t1_runs + t2_runs,
                    'winner': match.get('winner'),
                    'match_number': match.get('match_number'),
                }

                training_data.append(row)
            except (ValueError, AttributeError) as e:
                logger.debug(f"Skipping match due to parsing error: {e}")
                continue

        return pd.DataFrame(training_data)


def main():
    """Main scraping function."""
    # Setup logging
    logger.remove()
    logger.add(
        sys.stdout,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO"
    )

    logger.info("="*60)
    logger.info("Advanced Cricket Scraper")
    logger.info("="*60)

    # For now, use the data_extractor which uses webReader
    from scrapers.data_extractor import CrexDataExtractor

    extractor = CrexDataExtractor()

    # Run extraction
    matches, players, venues = extractor.run_full_extraction()

    # Enrich match data
    scraper = AdvancedCrexScraper()
    enriched_matches = scraper.enrich_match_data(matches)

    # Save enriched data
    scraper.save_to_csv(enriched_matches, "matches_enriched.csv")

    # Create training dataset
    training_df = scraper.create_training_dataset(enriched_matches)
    if not training_df.empty:
        training_path = scraper.output_dir / "training_data.csv"
        training_df.to_csv(training_path, index=False)
        logger.info(f"\n✓ Training dataset created: {len(training_df)} samples")
        logger.info(f"  Columns: {list(training_df.columns)}")


if __name__ == "__main__":
    main()
