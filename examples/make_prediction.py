"""
Complete example: Make predictions for cricket matches
Demonstrates how to use the trained model for predictions
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import joblib
import numpy as np
import pandas as pd
from loguru import logger
from utils.metrics import ModelMonitor, setup_logging


def load_model(model_path: str = "models/best_model.pkl"):
    """Load trained model.

    Args:
        model_path: Path to saved model

    Returns:
        Loaded model
    """
    try:
        model = joblib.load(model_path)
        logger.info(f"✓ Model loaded from {model_path}")
        return model
    except Exception as e:
        logger.error(f"❌ Error loading model: {e}")
        raise


def prepare_match_input(match_data: dict) -> np.ndarray:
    """Prepare match input for prediction.

    Args:
        match_data: Dictionary with match information

    Returns:
        Feature array for prediction
    """
    # Extract features
    features = {
        "team1_avg": match_data.get("team1_avg", 30),
        "team2_avg": match_data.get("team2_avg", 30),
        "team1_sr": match_data.get("team1_sr", 130),
        "team2_sr": match_data.get("team2_sr", 130),
        "team1_form": match_data.get("team1_form", 30),
        "team2_form": match_data.get("team2_form", 30),
        "pitch_batting": match_data.get("pitch_batting", 1),
        "team_strength_diff": match_data.get("team1_avg", 30) - match_data.get("team2_avg", 30),
        "team_sr_diff": match_data.get("team1_sr", 130) - match_data.get("team2_sr", 130),
        "avg_team_score": (match_data.get("team1_avg", 30) + match_data.get("team2_avg", 30)) / 2,
    }

    # Convert to array
    feature_array = np.array([[features[col] for col in [
        "team1_avg", "team2_avg", "team1_sr", "team2_sr",
        "team1_form", "team2_form", "pitch_batting",
        "team_strength_diff", "team_sr_diff", "avg_team_score"
    ]]])

    return feature_array


def predict_match(model, match_data: dict, monitor: ModelMonitor = None) -> dict:
    """Make prediction for a match.

    Args:
        model: Trained model
        match_data: Match input data
        monitor: Optional model monitor

    Returns:
        Prediction result
    """
    logger.info("Making match prediction...")

    # Prepare input
    X = prepare_match_input(match_data)

    # Make prediction
    prediction = model.predict(X)[0]

    # Calculate confidence interval (simple approximation)
    prediction_std = np.std([model.predict(X + np.random.randn(*X.shape) * 0.1)[0] for _ in range(100)])
    confidence_interval = (prediction - 2 * prediction_std, prediction + 2 * prediction_std)

    result = {
        "team1": match_data.get("team1", "Team 1"),
        "team2": match_data.get("team2", "Team 2"),
        "venue": match_data.get("venue", "Unknown"),
        "predicted_total_runs": round(float(prediction), 2),
        "confidence_interval": (
            round(float(confidence_interval[0]), 2),
            round(float(confidence_interval[1]), 2)
        ),
        "prediction_std": round(float(prediction_std), 2),
    }

    # Log prediction if monitor provided
    if monitor:
        monitor.log_prediction(
            model_name="best_model",
            input_data=match_data,
            prediction=prediction,
        )

    logger.info(f"✓ Prediction: {result['predicted_total_runs']} runs")
    logger.info(f"  Confidence interval: {result['confidence_interval']}")

    return result


def batch_predict(model, matches: list, monitor: ModelMonitor = None) -> list:
    """Make predictions for multiple matches.

    Args:
        model: Trained model
        matches: List of match dictionaries
        monitor: Optional model monitor

    Returns:
        List of prediction results
    """
    logger.info(f"Making predictions for {len(matches)} matches...")

    results = []
    for i, match_data in enumerate(matches):
        logger.info(f"\nMatch {i + 1}/{len(matches)}")
        result = predict_match(model, match_data, monitor)
        results.append(result)

    logger.info(f"\n✓ Completed {len(results)} predictions")

    return results


def main():
    """Run prediction examples."""

    # Setup logging
    setup_logging(log_level="INFO", log_file="logs/predictions.log")

    logger.info("="*70)
    logger.info("CRICKET MATCH PREDICTION")
    logger.info("="*70)

    # Initialize monitor
    monitor = ModelMonitor()

    # Load model
    logger.info("\n📥 Loading trained model...")
    model = load_model("models/best_model.pkl")

    # Example 1: Single match prediction
    logger.info("\n" + "="*70)
    logger.info("EXAMPLE 1: Single Match Prediction")
    logger.info("="*70)

    match1 = {
        "team1": "CSK",
        "team2": "MI",
        "venue": "Chennai",
        "team1_avg": 32.5,
        "team2_avg": 30.2,
        "team1_sr": 138.5,
        "team2_sr": 132.1,
        "team1_form": 35.0,
        "team2_form": 28.5,
        "pitch_batting": 1,
    }

    result1 = predict_match(model, match1, monitor)

    print(f"\n📊 Prediction Result:")
    print(f"  Match: {result1['team1']} vs {result1['team2']} at {result1['venue']}")
    print(f"  Predicted Total Runs: {result1['predicted_total_runs']}")
    print(f"  Confidence Interval: {result1['confidence_interval']}")

    # Example 2: Batch predictions
    logger.info("\n" + "="*70)
    logger.info("EXAMPLE 2: Batch Predictions")
    logger.info("="*70)

    matches_batch = [
        {
            "team1": "RCB",
            "team2": "KKR",
            "venue": "Bangalore",
            "team1_avg": 31.0,
            "team2_avg": 29.5,
            "team1_sr": 142.0,
            "team2_sr": 135.0,
            "team1_form": 33.0,
            "team2_form": 27.0,
            "pitch_batting": 1,
        },
        {
            "team1": "SRH",
            "team2": "DC",
            "venue": "Hyderabad",
            "team1_avg": 28.5,
            "team2_avg": 30.8,
            "team1_sr": 129.0,
            "team2_sr": 134.5,
            "team1_form": 26.0,
            "team2_form": 32.0,
            "pitch_batting": 0,
        },
        {
            "team1": "RR",
            "team2": "GT",
            "venue": "Jaipur",
            "team1_avg": 29.8,
            "team2_avg": 31.2,
            "team1_sr": 136.0,
            "team2_sr": 131.0,
            "team1_form": 30.5,
            "team2_form": 29.0,
            "pitch_batting": 1,
        },
    ]

    batch_results = batch_predict(model, matches_batch, monitor)

    print(f"\n📊 Batch Prediction Results:")
    for i, result in enumerate(batch_results, 1):
        print(f"\n  {i}. {result['team1']} vs {result['team2']} at {result['venue']}")
        print(f"     Predicted Runs: {result['predicted_total_runs']}")

    # Example 3: What-if analysis
    logger.info("\n" + "="*70)
    logger.info("EXAMPLE 3: What-If Analysis")
    logger.info("="*70)

    print("\n📊 Impact of different pitch conditions:")

    base_match = {
        "team1": "CSK",
        "team2": "MI",
        "venue": "Chennai",
        "team1_avg": 30.0,
        "team2_avg": 30.0,
        "team1_sr": 130.0,
        "team2_sr": 130.0,
        "team1_form": 30.0,
        "team2_form": 30.0,
    }

    pitch_scenarios = [
        ("Batting-friendly", 1),
        ("Balanced", 0),
        ("Bowling-friendly", 0),
    ]

    for scenario_name, pitch_value in pitch_scenarios:
        base_match["pitch_batting"] = pitch_value
        result = predict_match(model, base_match)
        print(f"  {scenario_name}: {result['predicted_total_runs']} runs")

    # Save predictions log
    logger.info("\n💾 Saving predictions log...")
    monitor.save_predictions_log()

    # Calculate metrics (if actuals available)
    logger.info("\n📈 Model Performance Metrics:")
    metrics = monitor.calculate_model_metrics()
    if metrics:
        print(f"  Total Predictions: {metrics['total_predictions']}")
        if metrics['valid_predictions'] > 0:
            print(f"  MAE: {metrics['mae']:.2f}")
            print(f"  RMSE: {metrics['rmse']:.2f}")
            print(f"  MAPE: {metrics['mape']:.2f}%")

    logger.info("\n" + "="*70)
    logger.info("✅ PREDICTION COMPLETE")
    logger.info("="*70)

    return {
        "single_prediction": result1,
        "batch_predictions": batch_results,
        "monitor": monitor,
    }


if __name__ == "__main__":
    result = main()

    print("\n🎉 Prediction Examples Complete!")
    print(f"Made {result['monitor'].predictions_log.__len__()} predictions")
