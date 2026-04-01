"""
Monitoring, logging, and MLOps utilities
Provides comprehensive monitoring, logging, and model tracking capabilities
"""

import logging
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
from loguru import logger as loguru_logger
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import pandas as pd
import numpy as np


class ModelMonitor:
    """Monitor model performance in production."""

    def __init__(self, log_dir: str = "logs/monitoring"):
        """Initialize model monitor.

        Args:
            log_dir: Directory to save monitoring logs
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.predictions_log = []

        loguru_logger.add(
            self.log_dir / "model_monitor_{time}.log",
            rotation="10 MB",
            retention="30 days",
        )

    def log_prediction(
        self,
        model_name: str,
        input_data: Dict[str, Any],
        prediction: Any,
        actual_value: Optional[Any] = None,
        timestamp: Optional[str] = None,
    ):
        """Log a prediction.

        Args:
            model_name: Name of the model
            input_data: Input features
            prediction: Predicted value
            actual_value: Actual value (if available)
            timestamp: Prediction timestamp
        """
        if timestamp is None:
            timestamp = datetime.now().isoformat()

        log_entry = {
            "timestamp": timestamp,
            "model_name": model_name,
            "input_data": input_data,
            "prediction": prediction,
            "actual_value": actual_value,
        }

        self.predictions_log.append(log_entry)

        loguru_logger.info(
            f"Prediction logged - Model: {model_name}, "
            f"Prediction: {prediction}, Actual: {actual_value}"
        )

    def calculate_model_metrics(self) -> Dict[str, float]:
        """Calculate metrics from logged predictions.

        Returns:
            Dictionary of performance metrics
        """
        if not self.predictions_log:
            loguru_logger.warning("No predictions logged")
            return {}

        # Filter entries with actual values
        valid_predictions = [
            p for p in self.predictions_log if p.get("actual_value") is not None
        ]

        if not valid_predictions:
            loguru_logger.warning("No predictions with actual values")
            return {}

        predictions = [p["prediction"] for p in valid_predictions]
        actuals = [p["actual_value"] for p in valid_predictions]

        # Calculate metrics
        mae = np.mean(np.abs(np.array(predictions) - np.array(actuals)))
        rmse = np.sqrt(np.mean((np.array(predictions) - np.array(actuals)) ** 2))
        mape = np.mean(np.abs((np.array(actuals) - np.array(predictions)) / np.array(actuals))) * 100

        metrics = {
            "total_predictions": len(self.predictions_log),
            "valid_predictions": len(valid_predictions),
            "mae": float(mae),
            "rmse": float(rmse),
            "mape": float(mape),
        }

        loguru_logger.info(f"Model metrics: {metrics}")

        return metrics

    def detect_drift(
        self, reference_data: pd.DataFrame, current_data: pd.DataFrame, threshold: float = 0.1
    ) -> Dict[str, Any]:
        """Detect data drift.

        Args:
            reference_data: Reference/training data distribution
            current_data: Current data distribution
            threshold: Drift threshold

        Returns:
            Dictionary with drift detection results
        """
        drift_detected = False
        drifted_features = []

        for col in reference_data.columns:
            if col not in current_data.columns:
                continue

            # Calculate mean difference
            ref_mean = reference_data[col].mean()
            curr_mean = current_data[col].mean()

            if ref_mean != 0:
                diff = abs((curr_mean - ref_mean) / ref_mean)
            else:
                diff = abs(curr_mean - ref_mean)

            if diff > threshold:
                drift_detected = True
                drifted_features.append({"feature": col, "drift": diff})

        result = {
            "drift_detected": drift_detected,
            "drifted_features": drifted_features,
            "timestamp": datetime.now().isoformat(),
        }

        if drift_detected:
            loguru_logger.warning(f"Data drift detected: {drifted_features}")
        else:
            loguru_logger.info("No data drift detected")

        return result

    def save_predictions_log(self, filename: str = "predictions_log.json"):
        """Save predictions log to file.

        Args:
            filename: Output filename
        """
        output_path = self.log_dir / filename

        with open(output_path, "w") as f:
            json.dump(self.predictions_log, f, indent=2)

        loguru_logger.info(f"Predictions log saved to {output_path}")


class MLOpsTracker:
    """MLOps tracking with MLflow."""

    def __init__(self, tracking_uri: str = "mlruns", experiment_name: str = "cricket_predictions"):
        """Initialize MLOps tracker.

        Args:
            tracking_uri: MLflow tracking URI
            experiment_name: Name of experiment
        """
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

        self.experiment_name = experiment_name

        loguru_logger.info(f"MLOps tracking initialized: {experiment_name}")

    def start_run(self, run_name: Optional[str] = None):
        """Start a new MLflow run.

        Args:
            run_name: Name of the run
        """
        self.run = mlflow.start_run(run_name=run_name)
        loguru_logger.info(f"Started MLflow run: {self.run.info.run_name}")

    def log_params(self, params: Dict[str, Any]):
        """Log model parameters.

        Args:
            params: Dictionary of parameters
        """
        mlflow.log_params(params)
        loguru_logger.info(f"Logged {len(params)} parameters")

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        """Log model metrics.

        Args:
            metrics: Dictionary of metrics
            step: Training step
        """
        mlflow.log_metrics(metrics, step=step)
        loguru_logger.info(f"Logged {len(metrics)} metrics")

    def log_model(self, model: Any, model_name: str = "model"):
        """Log trained model.

        Args:
            model: Trained model object
            model_name: Name of the model
        """
        if model_name == "model":
            mlflow.sklearn.log_model(model, "model")
        else:
            mlflow.xgboost.log_model(model, "model")

        loguru_logger.info(f"Logged model: {model_name}")

    def log_artifact(self, file_path: str, artifact_path: Optional[str] = None):
        """Log artifact file.

        Args:
            file_path: Path to file
            artifact_path: Artifact path in MLflow
        """
        mlflow.log_artifact(file_path, artifact_path)
        loguru_logger.info(f"Logged artifact: {file_path}")

    def log_dataset(self, df: pd.DataFrame, dataset_name: str = "dataset"):
        """Log dataset as artifact.

        Args:
            df: Dataset DataFrame
            dataset_name: Name of dataset
        """
        # Save to temp file
        temp_path = Path(f"/tmp/{dataset_name}.csv")
        df.to_csv(temp_path, index=False)

        # Log as artifact
        self.log_artifact(str(temp_path), dataset_name)

        # Clean up
        temp_path.unlink()

    def end_run(self, status: str = "FINISHED"):
        """End current MLflow run.

        Args:
            status: Run status (FINISHED, FAILED, KILLED)
        """
        mlflow.end_run(status=status)
        loguru_logger.info(f"Ended MLflow run with status: {status}")

    def get_best_model(self, metric_name: str = "mae") -> Optional[str]:
        """Get best model from experiment.

        Args:
            metric_name: Metric to optimize

        Returns:
            Run ID of best model
        """
        experiment = mlflow.get_experiment_by_name(self.experiment_name)

        if not experiment:
            loguru_logger.error(f"Experiment not found: {self.experiment_name}")
            return None

        runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])

        if runs.empty:
            loguru_logger.warning("No runs found")
            return None

        # Sort by metric (lower is better for mae)
        best_run = runs.sort_values(f"metrics.{metric_name}").iloc[0]

        loguru_logger.info(f"Best model: {best_run['run_id']}")

        return best_run["run_id"]

    def load_model(self, run_id: str, model_type: str = "sklearn"):
        """Load model from MLflow run.

        Args:
            run_id: MLflow run ID
            model_type: Type of model ('sklearn' or 'xgboost')

        Returns:
            Loaded model
        """
        model_uri = f"runs:/{run_id}/model"

        if model_type == "sklearn":
            model = mlflow.sklearn.load_model(model_uri)
        else:
            model = mlflow.xgboost.load_model(model_uri)

        loguru_logger.info(f"Loaded model from run: {run_id}")

        return model


class PerformanceTracker:
    """Track and log model performance over time."""

    def __init__(self, output_dir: str = "results/performance"):
        """Initialize performance tracker.

        Args:
            output_dir: Directory to save performance logs
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.performance_history = []

    def log_performance(
        self,
        model_name: str,
        metrics: Dict[str, float],
        timestamp: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """Log model performance.

        Args:
            model_name: Name of the model
            metrics: Dictionary of metrics
            timestamp: Timestamp
            metadata: Additional metadata
        """
        if timestamp is None:
            timestamp = datetime.now().isoformat()

        log_entry = {
            "timestamp": timestamp,
            "model_name": model_name,
            "metrics": metrics,
            "metadata": metadata or {},
        }

        self.performance_history.append(log_entry)

        loguru_logger.info(f"Performance logged - Model: {model_name}, Metrics: {metrics}")

    def get_performance_history(self, model_name: Optional[str] = None) -> pd.DataFrame:
        """Get performance history.

        Args:
            model_name: Filter by model name (None = all models)

        Returns:
            DataFrame with performance history
        """
        df = pd.DataFrame(self.performance_history)

        if model_name and not df.empty:
            df = df[df["model_name"] == model_name]

        return df

    def plot_performance_trend(self, model_name: str, metric: str = "mae"):
        """Plot performance trend over time.

        Args:
            model_name: Name of the model
            metric: Metric to plot
        """
        import matplotlib.pyplot as plt

        df = self.get_performance_history(model_name)

        if df.empty or metric not in df.columns:
            loguru_logger.warning(f"No data to plot for {model_name}/{metric}")
            return

        # Extract metric values
        metric_values = []
        for _, row in df.iterrows():
            metric_val = row["metrics"].get(metric)
            if metric_val is not None:
                metric_values.append({"timestamp": row["timestamp"], metric: metric_val})

        if not metric_values:
            loguru_logger.warning(f"No {metric} values found")
            return

        plot_df = pd.DataFrame(metric_values)
        plot_df["timestamp"] = pd.to_datetime(plot_df["timestamp"])

        plt.figure(figsize=(10, 6))
        plt.plot(plot_df["timestamp"], plot_df[metric], marker="o")
        plt.title(f"{model_name} - {metric.upper()} Trend")
        plt.xlabel("Time")
        plt.ylabel(metric.upper())
        plt.xticks(rotation=45)
        plt.tight_layout()

        # Save plot
        plot_path = self.output_dir / f"{model_name}_{metric}_trend.png"
        plt.savefig(plot_path)
        plt.close()

        loguru_logger.info(f"Performance trend plot saved to {plot_path}")

    def save_performance_history(self, filename: str = "performance_history.json"):
        """Save performance history to file.

        Args:
            filename: Output filename
        """
        output_path = self.output_dir / filename

        with open(output_path, "w") as f:
            json.dump(self.performance_history, f, indent=2)

        loguru_logger.info(f"Performance history saved to {output_path}")


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None):
    """Setup comprehensive logging.

    Args:
        log_level: Logging level
        log_file: Optional log file path
    """
    # Remove default handler
    loguru_logger.remove()

    # Console handler
    loguru_logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        level=log_level,
        colorize=True,
    )

    # File handler
    if log_file:
        loguru_logger.add(
            log_file,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
            level=log_level,
            rotation="10 MB",
            retention="30 days",
            compression="zip",
        )

    loguru_logger.info(f"Logging configured: {log_level}")


def main():
    """Example usage of MLOps utilities."""
    import sys

    # Setup logging
    setup_logging(log_level="INFO", log_file="logs/mlops.log")

    loguru_logger.info("Testing MLOps utilities")

    # Model monitor
    monitor = ModelMonitor()

    # Log some predictions
    for i in range(5):
        monitor.log_prediction(
            model_name="test_model",
            input_data={"feature1": i, "feature2": i * 2},
            prediction=i * 3,
            actual_value=i * 3 + np.random.randn(),
        )

    # Calculate metrics
    metrics = monitor.calculate_model_metrics()
    print(f"Metrics: {metrics}")

    # MLOps tracker
    tracker = MLOpsTracker(experiment_name="test_experiment")

    tracker.start_run(run_name="test_run")
    tracker.log_params({"param1": 10, "param2": 20})
    tracker.log_metrics({"mae": 5.2, "rmse": 7.1})
    tracker.end_run()

    # Performance tracker
    perf_tracker = PerformanceTracker()

    for i in range(5):
        perf_tracker.log_performance(
            model_name="test_model",
            metrics={"mae": 5.0 - i * 0.5, "rmse": 7.0 - i * 0.7},
        )

    history_df = perf_tracker.get_performance_history("test_model")
    print(f"Performance history:\n{history_df}")

    loguru_logger.info("MLOps utilities test complete!")


if __name__ == "__main__":
    import sys
    main()
