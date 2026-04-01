# Cricket Data Scraper Guide

## 🌐 Scraping crex.com for Cricket Data

This scraper extracts live and finished cricket match data from crex.com and saves it to CSV files for training your prediction models.

## 📁 Files Created

- `scrapers/data_extractor.py` - Main scraper using webReader API
- `scrapers/scrape_runner.py` - Advanced scraper with enrichment
- `scrapers/run_scraper.py` - Quick run script
- `scrapers/__init__.py` - Package initialization

## 🚀 Quick Start

### Run the Scraper

```bash
# Method 1: Direct script
python scrapers/run_scraper.py

# Method 2: Module
python -m scrapers.data_extractor

# Method 3: From Python
from scrapers.data_extractor import CrexDataExtractor
extractor = CrexDataExtractor()
matches, players, venues = extractor.run_full_extraction()
```

## 📊 Output Data

### CSV Files Created

#### 1. **matches.csv**
Basic match information:
- Match number (e.g., "18th T20")
- Format (T20, ODI, TEST)
- Teams (team1, team2)
- Venue
- Scores (team1_score, team2_score)
- Match status
- Winner
- Timestamp

#### 2. **players.csv**
Player information:
- Name
- Team
- Role (placeholder)
- Statistics (placeholder for enrichment)
- Data source

#### 3. **venues.csv**
Venue information:
- Name
- Location
- Average statistics (to be calculated)
- Pitch type
- Ground size

#### 4. **matches_enriched.csv** (optional)
Enriched match data with:
- Total runs
- Format categories
- Overs per innings
- Additional features

#### 5. **training_data.csv** (optional)
Ready-to-use training dataset with:
- Team names
- Scores and wickets
- Winner label
- All features for model training

## 🔍 Scraping Process

### 1. **Data Extraction**
```
crex.com → webReader → markdown content → parse matches → extract data
```

### 2. **Data Parsing**
- Match blocks identified by `###` headers
- Team names extracted from uppercase text
- Scores parsed from patterns like "123/5 (20.0)"
- Results extracted from "won by" patterns

### 3. **Data Storage**
- Parsed data converted to structured dictionaries
- Saved to CSV files in `data/raw/scraped/`
- Multiple CSV formats for different use cases

## 📝 Example Data

### Match Entry
```csv
match_number,format,venue,team1,team2,team1_score,team2_score,status,winner
18th,T20,Arun Jaitley Stadium,India,Namibia,,,Scheduled,
17th,T20,Wankhede Stadium,NEP,ITA,123/9.3,124-0,Finished,ITA
16th,T20,Pallekele,SL,OMA,225-5.0,120-9.0,Finished,SL
```

### Training Entry
```csv
team1,team2,venue,format,team1_runs,team1_wickets,team2_runs,team2_wickets,total_runs,winner
NEP,ITA,Wankhede Stadium,T20,123,9,124,0,247,ITA
SL,OMA,Pallekele,T20,225,5,120,9,345,SL
```

## 🔄 Regular Scraping

### Schedule Automated Scraping

```bash
# Using cron (Linux/Mac)
# Run every hour
0 * * * * cd /path/to/cricket && python scrapers/run_scraper.py

# Using Task Scheduler (Windows)
# Create scheduled task to run python scrapers/run_scraper.py
```

### Python Script for Scheduled Scraping

```python
import time
from scrapers.data_extractor import CrexDataExtractor

while True:
    extractor = CrexDataExtractor()
    matches, _, _ = extractor.run_full_extraction()

    # Wait 1 hour before next scrape
    time.sleep(3600)
```

## 🛠️ Customization

### Modify Scraping Logic

Edit `scrapers/data_extractor.py`:

```python
# Change output directory
extractor = CrexDataExtractor(output_dir="my_custom_dir")

# Parse specific match types
matches = [m for m in matches if m['format'] == 'T20']

# Filter by venue
matches = [m for m in matches if 'Mumbai' in m.get('venue', '')]
```

### Add New Data Fields

```python
def _parse_match_section(self, section: str):
    # Add custom parsing
    match_data['custom_field'] = extract_custom_data(section)
    return match_data
```

## 📈 Data Enrichment

### Calculate Venue Averages

```python
import pandas as pd

# Load matches
df = pd.read_csv('data/raw/scraped/matches.csv')

# Calculate venue stats
venue_stats = df.groupby('venue').agg({
    'team1_score': lambda x: x.str.split('/').str[0].astype(int).mean(),
    'team2_score': lambda x: x.str.split('/').str[0].astype(int).mean(),
}).reset_index()

venue_stats.to_csv('data/raw/scraped/venue_stats.csv', index=False)
```

### Calculate Player Form

```python
# Calculate recent form from match history
player_form = df.groupby('team1').agg({
    'winner': lambda x: (x == df['team1']).sum() / len(x)
}).reset_index()
```

## 🚧 Troubleshooting

### No Data Extracted

**Problem:** Scraper returns 0 matches

**Solutions:**
1. Check if crex.com is accessible
2. Verify webReader API is working
3. Check logs in `logs/scraper.log`

### Parse Errors

**Problem:** Scores not parsed correctly

**Solutions:**
1. Check score format in source data
2. Update regex patterns in `_parse_teams_and_scores()`
3. Add custom parsing for edge cases

### Missing Fields

**Problem:** Some fields are empty

**Solutions:**
1. Check if field exists in source data
2. Update field extraction logic
3. Add default values for missing data

## 📊 Data Quality

### Validation Checks

```python
# Check for missing values
df.isnull().sum()

# Check score ranges
df['team1_score'].str.split('/').str[0].astype(int).describe()

# Check for duplicates
df.duplicated().sum()
```

### Data Cleaning

```python
# Remove invalid matches
df = df[df['team1_score'].notna()]

# Standardize team names
df['team1'] = df['team1'].str.strip().str.upper()

# Fill missing values
df['venue'].fillna('Unknown', inplace=True)
```

## 🎯 Use Cases

### 1. **Train Prediction Models**

```python
import pandas as pd
from models.runs_predictor import RunsPredictor

# Load training data
df = pd.read_csv('data/raw/scraped/training_data.csv')

# Prepare features
X = df[['venue', 'format', 'team1', 'team2']]
y = df['total_runs']

# Train model
predictor = RunsPredictor()
predictor.train(X, y)
```

### 2. **Get Live Match Data**

```python
from scrapers.data_extractor import CrexDataExtractor

extractor = CrexDataExtractor()
matches = extractor.extract_matches_from_homepage()

# Filter live matches
live_matches = [m for m in matches if m['status'] == 'Live']
```

### 3. **Historical Analysis**

```python
# Analyze venue performance
venue_analysis = df.groupby('venue').agg({
    'total_runs': ['mean', 'max', 'min'],
    'winner': 'count'
}).round(2)
```

## 📝 Next Steps

1. **Run Initial Scrape**
   ```bash
   python scrapers/run_scraper.py
   ```

2. **Review Data Quality**
   ```bash
   head data/raw/scraped/matches.csv
   head data/raw/scraped/players.csv
   ```

3. **Train Models**
   ```python
   # Use scraped data for training
   python models/train_models.py
   ```

4. **Schedule Regular Scrapes**
   - Set up cron job or scheduled task
   - Monitor data quality
   - Retrain models periodically

## 🔗 Integration

### Connect to Prediction Pipeline

```python
from scrapers.data_extractor import CrexDataExtractor
from agents.cricket_agent import CricketPredictionAgent

# Scrape live match
extractor = CrexDataExtractor()
matches = extractor.extract_matches_from_homepage()

# Get prediction for live match
if matches:
    live_match = matches[0]
    # Convert to MatchInput and predict
    prediction = agent.predict(match_input)
```

## 📞 Support

For issues or questions:
- Check logs in `logs/scraper.log`
- Review parsing logic in `scrapers/data_extractor.py`
- Test with sample data from crex.com

---

**Happy Scraping! 🏏**
