# Cricket Match Prediction Agent

An advanced ML-based system for predicting cricket match outcomes across multiple dimensions.

## Features

- **Runs Prediction**: Predict runs at 6, 10, 15, and 20 overs
- **Total Runs**: Forecast match total runs
- **Boundaries**: Predict total fours and sixes
- **Wickets**: Forecast total wickets
- **Batsmen Performance**: Individual batsmen predictions (runs, fours, sixes)
- **Match Winner**: Predict winning team
- **🆕 Data Scraper**: Extract live match data from crex.com

## Architecture

The system uses an ensemble of XGBoost models trained on historical match data, player statistics, ground conditions, and pitch reports.

```
Input Data → Analysis Agents → Feature Engineering → Model Ensemble → Predictions
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed system design.
See [SCRAPER_GUIDE.md](SCRAPER_GUIDE.md) for data scraping instructions.

## Data Collection

### Scrape Live Data from crex.com

```bash
# Run the scraper to extract current match data
python scrapers/run_scraper.py

# Data will be saved to data/raw/scraped/
# - matches.csv
# - players.csv
# - venues.csv
# - training_data.csv
```

See [SCRAPER_GUIDE.md](SCRAPER_GUIDE.md) for detailed scraping instructions.

## Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

```python
from api.main import app
from agents.cricket_agent import CricketPredictionAgent

# Initialize agent
agent = CricketPredictionAgent()

# Prepare input data
match_data = {
    "team1": "India",
    "team2": "Australia",
    "venue": "Melbourne Cricket Ground",
    "pitch_report": "Batting-friendly pitch with good bounce...",
    "players": {
        "team1": ["Virat Kohli", "Rohit Sharma", ...],
        "team2": ["David Warner", "Steve Smith", ...]
    },
    "match_info": {
        "format": "T20",
        "date": "2024-01-15",
        "is_day_night": True
    }
}

# Get predictions
predictions = agent.predict(match_data)
print(predictions)
```

## API Usage

Start the API server:

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Make predictions:

```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -H "Content-Type: application/json" \
  -d @match_data.json
```

## CLI Usage

```bash
# Predict from file
python -m api.cli predict --input match_data.json

# Interactive mode
python -m api.cli interactive
```

## Project Structure

```
cricket/
├── agents/          # Analysis agents (ground, player, match)
├── models/          # Prediction models
├── features/        # Feature engineering
├── api/             # REST API and CLI
├── utils/           # Utilities
├── config/          # Configuration
├── data/            # Data storage
├── tests/           # Tests
└── notebooks/       # Exploration notebooks
```

## Data Format

### Input Schema

```json
{
  "team1": "Team Name",
  "team2": "Team Name",
  "venue": "Venue Name",
  "pitch_report": "Text description of pitch...",
  "players": {
    "team1": [
      {
        "name": "Player Name",
        "role": "Batsman/Bowler/All-rounder",
        "stats": {
          "matches": 100,
          "runs": 3500,
          "avg": 38.5,
          "sr": 138.2,
          "fours": 280,
          "sixes": 120
        }
      }
    ]
  },
  "match_info": {
    "format": "T20",
    "date": "2024-01-15",
    "is_day_night": true
  }
}
```

### Output Schema

```json
{
  "predictions": {
    "runs_at_overs": {
      "over_6": {"team1": 55, "team2": 52},
      "over_10": {"team1": 92, "team2": 88},
      "over_15": {"team1": 140, "team2": 135},
      "over_20": {"team1": 185, "team2": 178}
    },
    "total_runs": {"team1": 185, "team2": 178},
    "boundaries": {
      "fours": {"team1": 28, "team2": 25},
      "sixes": {"team1": 12, "team2": 10}
    },
    "wickets": {"team1": 5, "team2": 6},
    "batsmen": [
      {
        "name": "Player Name",
        "predicted_runs": 45,
        "predicted_fours": 5,
        "predicted_sixes": 2
      }
    ],
    "match_winner": {
      "team": "Team1",
      "confidence": 0.72
    }
  },
  "model_metadata": {
    "model_version": "v1.0.0",
    "timestamp": "2024-01-15T10:30:00Z"
  }
}
```

## Model Training

Train models on historical data:

```python
from models.training import train_all_models

# Train all models
train_all_models(
    data_path="data/processed/historical_matches.csv",
    output_dir="data/models/",
    test_size=0.2
)
```

## Testing

```bash
# Run all tests
pytest tests/

# Run specific test
pytest tests/test_models.py -v

# Coverage report
pytest --cov=. tests/
```

## Configuration

Edit `config/settings.py` or use environment variables:

```bash
export API_PORT=8000
export LOG_LEVEL=DEBUG
export MODEL_VERSION=latest
```

## License

MIT License

## Contributing

Contributions welcome! Please open an issue or submit a PR.

# cricket
