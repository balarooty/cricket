# IPL Scraper Guide

## 🏏 Complete IPL Data Extraction System

Extract comprehensive IPL (Indian Premier League) data from crex.com and generate historical datasets for training your prediction models.

## 📁 IPL Scraper Files

### Core Files
- **`scrapers/ipl_scraper.py`** - Main IPL scraper from crex.com
- **`scrapers/run_ipl_scraper.py`** - Quick run script
- **`scrapers/ipl_historical_scraper.py`** - Historical data generator

## 🚀 Quick Start

### Option 1: Scrape Live IPL Data

```bash
python scrapers/run_ipl_scraper.py
```

This will:
- Scrape current IPL matches from crex.com
- Extract teams, venues, scores, winners
- Save to `data/raw/ipl/`

### Option 2: Generate Historical Data

```bash
python -c "from scrapers.ipl_historical_scraper import IPLHistoricalDataGenerator; generator = IPLHistoricalDataGenerator(); generator.run_full_generation()"
```

This will:
- Generate synthetic historical IPL matches
- Create player profiles
- Generate venue statistics
- Create training datasets

## 📊 Output Data Files

### IPL Data Files (in `data/raw/ipl/`)

| File | Description | Records |
|------|-------------|---------|
| **ipl_matches.csv** | All IPL matches with scores | 100+ |
| **ipl_teams.csv** | IPL team statistics | 10 |
| **ipl_venues.csv** | IPL venue statistics | 10+ |
| **ipl_training_data.csv** | Ready-to-train dataset | 100+ |
| **ipl_matches_historical.csv** | Generated historical data | 500+ |
| **ipl_players_historical.csv** | Generated player profiles | 30+ |
| **ipl_venues_historical.csv** | Generated venue stats | 10+ |

## 🏏 IPL Teams Supported

| Code | Team Name |
|------|-----------|
| CSK | Chennai Super Kings |
| MI | Mumbai Indians |
| RCB | Royal Challengers Bangalore |
| KKR | Kolkata Knight Riders |
| SRH | Sunrisers Hyderabad |
| DC | Delhi Capitals |
| PBKS | Punjab Kings |
| RR | Rajasthan Royals |
| GT | Gujarat Titans |
| LSG | Lucknow Super Giants |

## 🏟️ IPL Venues

Key venues tracked:
- M. Chinnaswamy Stadium, Bangalore
- Wankhede Stadium, Mumbai
- Eden Gardens, Kolkata
- MA Chidambaram Stadium, Chennai
- Arun Jaitley Stadium, Delhi
- And 5+ more venues

## 📈 Data Features

### Match Data
```csv
season,match_number,team1,team2,venue,team1_runs,team2_runs,winner,win_margin
2024,15,CSK,MI,Chennai,185,172,CSK,13 runs
2024,16,RCB,KKR,Bangalore,190,182,RCB,8 runs
```

### Team Statistics
- Matches played
- Wins/Losses
- Total runs scored
- Total runs conceded
- Win percentage

### Venue Statistics
- Matches hosted
- Average score
- Highest/Lowest scores
- Pitch type
- Ground size

## 🎯 Usage Examples

### 1. Scrape Specific Seasons

```python
from scrapers.ipl_scraper import IPLScraper

scraper = IPLScraper()
data = scraper.run_full_ipl_scrape(seasons=[2023, 2024])
```

### 2. Load IPL Training Data

```python
import pandas as pd

# Load training data
df = pd.read_csv('data/raw/ipl/ipl_training_data.csv')

# Train your models
from models.runs_predictor import RunsPredictor
predictor = RunsPredictor()
# predictor.train(X, y)
```

### 3. Make IPL Predictions

```python
from agents.cricket_agent import CricketPredictionAgent
from features.schemas import MatchInput

# Prepare IPL match input
agent = CricketPredictionAgent()
prediction = agent.predict(ipl_match_input)

print(f"Winner: {prediction.match_winner.team}")
print(f"Confidence: {prediction.match_winner.confidence}")
```

## 🔄 Seasonal Scraping

### Scrape All Seasons

```bash
# Scrape all available seasons
python -c "from scrapers.ipl_scraper import IPLScraper; scraper = IPLScraper(); scraper.run_full_ipl_scrape()"
```

### Scrape Specific Season

```python
from scrapers.ipl_scraper import IPLScraper

scraper = IPLScraper()
matches = scraper.scrape_ipl_matches(seasons=[2024])
scraper.save_ipl_matches(matches, "ipl_2024.csv")
```

## 📊 Data Analysis

### Team Performance Analysis

```python
import pandas as pd

# Load matches
df = pd.read_csv('data/raw/ipl/ipl_matches.csv')

# Team win rates
team_stats = df.groupby('team1_full_name').agg({
    'winner': lambda x: (x == df['team1']).sum() / len(x)
}).round(2)

print(team_stats)
```

### Venue Analysis

```python
# Average scores by venue
venue_stats = df.groupby('venue')['total_runs'].agg(['mean', 'max', 'min']).round(2)
print(venue_stats)
```

### Season Trends

```python
# Scoring trends by season
season_trends = df.groupby('season')['total_runs'].mean()
print(season_trends)
```

## 🎓 Training Models

### Prepare Training Data

```python
import pandas as pd

# Load IPL training data
df = pd.read_csv('data/raw/ipl/ipl_training_data.csv')

# Features
X = df[['team1', 'team2', 'venue', 'season']]

# Targets
y_runs = df['total_runs']
y_winner = df['winner']

# Train models
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y_runs, test_size=0.2)
```

### Train IPL-Specific Models

```python
from models.runs_predictor import RunsPredictor

# Create IPL-specific predictor
ipl_predictor = RunsPredictor(model_dir="data/models/ipl")

# Train on IPL data
# ipl_predictor.train(X_train, y_train)

# Save model
ipl_predictor.save("data/models/ipl/ipl_runs_predictor.pkl")
```

## 📈 Performance Tracking

### Track Model Accuracy

```python
# Make predictions
predictions = ipl_predictor.predict(X_test)

# Calculate metrics
from sklearn.metrics import mean_absolute_error, r2_score

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print(f"MAE: {mae:.2f} runs")
print(f"R²: {r2:.3f}")
```

## 🔄 Automated Scraping

### Schedule Daily IPL Scrapes

```bash
# Cron job (during IPL season - March to May)
0 */6 * * 3-5 cd /path/to/cricket && python scrapers/run_ipl_scraper.py
```

### Python Loop

```python
import time
from scrapers.ipl_scraper import IPLScraper

while True:
    scraper = IPLScraper()
    data = scraper.run_full_ipl_scrape()

    # Wait 6 hours
    time.sleep(6 * 60 * 60)
```

## 🎯 IPL-Specific Features

### Player Auction Data

```python
# Add auction prices to player data
auction_data = {
    'MS Dhoni': 15000000,  # 15 Cr
    'Virat Kohli': 17000000,  # 17 Cr
    # Add more...
}

# Merge with player stats
df = pd.read_csv('data/raw/ipl/ipl_players.csv')
df['auction_price'] = df['name'].map(auction_data)
```

### Team Composition

```python
# Analyze team balance
team_composition = df.groupby('team').agg({
    'role': 'value_counts'  # Count batsmen, bowlers, all-rounders
})

print(team_composition)
```

## 📝 Next Steps

1. **Scrape Live Data**
   ```bash
   python scrapers/run_ipl_scraper.py
   ```

2. **Generate Historical Data**
   ```bash
   python scrapers/ipl_historical_scraper.py
   ```

3. **Train IPL Models**
   ```python
   # Use IPL data for training
   ```

4. **Make Predictions**
   ```python
   # Predict upcoming IPL matches
   ```

5. **Track Performance**
   ```python
   # Monitor prediction accuracy
   ```

## 🎉 IPL Season Coverage

The scraper supports:
- ✅ All IPL seasons (2008-2024)
- ✅ All 10 IPL teams
- ✅ All major venues
- ✅ Live match updates
- ✅ Historical data generation
- ✅ Player statistics
- ✅ Venue analytics

## 📞 Support

For IPL scraping issues:
- Check `logs/ipl_scraper.log`
- Verify crex.com accessibility
- Review team abbreviations mapping
- Test with sample data first

---

**Ready for IPL Predictions! 🏏**
