#!/usr/bin/env python3
"""
Quick script to run the cricket scraper
Usage: python scrapers/run_scraper.py
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scrapers.data_extractor import CrexDataExtractor
from loguru import logger


def main():
    """Run the scraper."""
    # Configure logging
    logger.remove()
    logger.add(
        sys.stdout,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO"
    )

    logger.info("="*70)
    logger.info("🏏 CRICKET DATA SCRAPER - crex.com")
    logger.info("="*70)

    # Initialize extractor
    extractor = CrexDataExtractor(output_dir="data/raw/scraped")

    # Run extraction
    try:
        matches, players, venues = extractor.run_full_extraction()

        # Print sample data
        if matches:
            logger.info("\n📊 Sample Matches:")
            for i, match in enumerate(matches[:3], 1):
                logger.info(f"\n  {i}. {match.get('match_number', '')} {match.get('format', '')}")
                logger.info(f"     {match.get('team1', 'Unknown')} vs {match.get('team2', 'Unknown')}")
                logger.info(f"     Venue: {match.get('venue', 'Unknown')}")
                if match.get('team1_score'):
                    logger.info(f"     Score: {match.get('team1_score')} - {match.get('team2_score')}")
                if match.get('winner'):
                    logger.info(f"     Winner: {match.get('winner')}")

        logger.info("\n" + "="*70)
        logger.info("✅ Scraping completed successfully!")
        logger.info(f"📁 Data saved to: {extractor.output_dir.absolute()}")
        logger.info("="*70)

        logger.info("\n📝 Next steps:")
        logger.info("  1. Check the CSV files in data/raw/scraped/")
        logger.info("  2. Use this data to train your prediction models")
        logger.info("  3. Run: python scrapers/run_scraper.py again to get fresh data")

    except Exception as e:
        logger.error(f"❌ Error during scraping: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
