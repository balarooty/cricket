#!/usr/bin/env python3
"""
Quick script to run the IPL scraper
Usage: python scrapers/run_ipl_scraper.py
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scrapers.ipl_scraper import IPLScraper
from loguru import logger


def main():
    """Run the IPL scraper."""
    # Configure logging
    logger.remove()
    logger.add(
        sys.stdout,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level="INFO"
    )

    logger.info("="*70)
    logger.info("🏏 IPL DATA SCRAPER - Indian Premier League")
    logger.info("="*70)

    # Initialize scraper
    scraper = IPLScraper(output_dir="data/raw/ipl")

    # Run extraction
    try:
        data = scraper.run_full_ipl_scrape()

        # Print team summary
        if data['teams']:
            logger.info("\n🏏 IPL Teams Summary:")
            logger.info(f"{'Team':<30} {'Matches':<10} {'Wins':<10} {'Losses':<10}")
            logger.info("-" * 60)
            for team in sorted(data['teams'], key=lambda x: x['matches'], reverse=True):
                logger.info(
                    f"{team['team_full_name'] or team['team_abbr']:<30} "
                    f"{team['matches']:<10} "
                    f"{team['wins']:<10} "
                    f"{team['losses']:<10}"
                )

        # Print venue summary
        if data['venues']:
            logger.info("\n🏟️  Top IPL Venues (by matches):")
            top_venues = sorted(data['venues'], key=lambda x: x['matches'], reverse=True)[:10]
            logger.info(f"{'Venue':<40} {'Matches':<10} {'Avg Score':<15}")
            logger.info("-" * 65)
            for venue in top_venues:
                logger.info(
                    f"{venue['venue']:<40} "
                    f"{venue['matches']:<10} "
                    f"{venue.get('avg_score', 'N/A'):<15}"
                )

        logger.info("\n" + "="*70)
        logger.info("✅ IPL scraping completed successfully!")
        logger.info(f"📁 Data saved to: {scraper.output_dir.absolute()}")
        logger.info("="*70)

        logger.info("\n📝 Files created:")
        logger.info("  1. ipl_matches.csv - All IPL match data")
        logger.info("  2. ipl_teams.csv - IPL team statistics")
        logger.info("  3. ipl_venues.csv - IPL venue statistics")
        logger.info("  4. ipl_training_data.csv - Ready for ML training")

        logger.info("\n🎯 Next steps:")
        logger.info("  1. Explore the data: head data/raw/ipl/ipl_matches.csv")
        logger.info("  2. Train IPL-specific models")
        logger.info("  3. Make IPL match predictions")

    except Exception as e:
        logger.error(f"❌ Error during IPL scraping: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
