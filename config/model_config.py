"""Model-specific configurations."""

from typing import Dict, Any
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Base model configuration."""

    name: str
    model_type: str  # xgboost, lightgbm, neural_net
    target_type: str  # regression, classification, count
    params: Dict[str, Any]


# Runs at overs models
RUNS_MODELS = {
    "over_6": ModelConfig(
        name="runs_over_6",
        model_type="xgboost",
        target_type="regression",
        params={
            "max_depth": 6,
            "learning_rate": 0.1,
            "n_estimators": 200,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
    ),
    "over_10": ModelConfig(
        name="runs_over_10",
        model_type="xgboost",
        target_type="regression",
        params={
            "max_depth": 6,
            "learning_rate": 0.1,
            "n_estimators": 200,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
    ),
    "over_15": ModelConfig(
        name="runs_over_15",
        model_type="xgboost",
        target_type="regression",
        params={
            "max_depth": 6,
            "learning_rate": 0.1,
            "n_estimators": 200,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
    ),
    "over_20": ModelConfig(
        name="runs_over_20",
        model_type="xgboost",
        target_type="regression",
        params={
            "max_depth": 6,
            "learning_rate": 0.1,
            "n_estimators": 200,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
        },
    ),
}

# Total runs model
TOTAL_RUNS_MODEL = ModelConfig(
    name="total_runs",
    model_type="xgboost",
    target_type="regression",
    params={
        "max_depth": 7,
        "learning_rate": 0.05,
        "n_estimators": 300,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    },
)

# Boundary models
BOUNDARIES_MODELS = {
    "fours": ModelConfig(
        name="total_fours",
        model_type="xgboost",
        target_type="regression",
        params={
            "max_depth": 5,
            "learning_rate": 0.1,
            "n_estimators": 150,
            "objective": "reg:squarederror",
        },
    ),
    "sixes": ModelConfig(
        name="total_sixes",
        model_type="xgboost",
        target_type="regression",
        params={
            "max_depth": 5,
            "learning_rate": 0.1,
            "n_estimators": 150,
            "objective": "reg:squarederror",
        },
    ),
}

# Wickets model
WICKETS_MODEL = ModelConfig(
    name="total_wickets",
    model_type="xgboost",
    target_type="regression",
    params={
        "max_depth": 5,
        "learning_rate": 0.1,
        "n_estimators": 150,
        "objective": "reg:squarederror",
    },
)

# Match winner model
WINNER_MODEL = ModelConfig(
    name="match_winner",
    model_type="xgboost",
    target_type="classification",
    params={
        "max_depth": 6,
        "learning_rate": 0.05,
        "n_estimators": 200,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
    },
)

# Batsmen models
BATSMEN_MODEL = ModelConfig(
    name="batsmen_predictions",
    model_type="xgboost",
    target_type="regression",
    params={
        "max_depth": 5,
        "learning_rate": 0.1,
        "n_estimators": 150,
        "objective": "reg:squarederror",
    },
)

# Feature groups
FEATURE_GROUPS = {
    "ground": [
        "venue_avg_runs",
        "venue_avg_wickets",
        "pitch_type",
        "ground_size",
        "is_day_night",
    ],
    "player": [
        "batting_avg",
        "strike_rate",
        "recent_form",
        "venue_avg",
        "vs_opponent_avg",
    ],
    "team": [
        "team_ranking",
        "recent_form",
        "head_to_head_win_rate",
        "home_advantage",
    ],
    "match": [
        "format",
        "season",
        "tournament_importance",
        "toss_winner",
    ],
}
