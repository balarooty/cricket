"""
Model evaluation and testing framework
Provides comprehensive evaluation metrics, cross-validation, and testing utilities
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from sklearn.model_selection import cross_val_score, KFold, TimeSeriesSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from loguru import logger
import json
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns


class ModelEvaluator:
    """Comprehensive model evaluation framework."""

    def __init__(self, output_dir: str = "results/evaluations"):
        """Initialize evaluator.

        Args:
            output_dir: Directory to save evaluation results
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results = {}

        logger.info("ModelEvaluator initialized")

    def evaluate_regression_model(
        self,
        model: Any,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_name: str = "model",
    ) -> Dict[str, float]:
        """Evaluate regression model.

        Args:
            model: Trained model
            X_test: Test features
            y_test: Test targets
            model_name: Name of model

        Returns:
            Dictionary of evaluation metrics
        """
        logger.info(f"Evaluating regression model: {model_name}")

        # Make predictions
        y_pred = model.predict(X_test)

        # Calculate metrics
        metrics = {
            "mae": mean_absolute_error(y_test, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
            "r2": r2_score(y_test, y_pred),
            "mape": self._calculate_mape(y_test, y_pred),
            "max_error": np.max(np.abs(y_test - y_pred)),
        }

        # Log results
        logger.info(f"  MAE: {metrics['mae']:.2f}")
        logger.info(f"  RMSE: {metrics['rmse']:.2f}")
        logger.info(f"  R²: {metrics['r2']:.3f}")
        logger.info(f"  MAPE: {metrics['mape']:.2f}%")

        # Store results
        self.results[model_name] = {
            "type": "regression",
            "metrics": metrics,
            "timestamp": datetime.now().isoformat(),
        }

        return metrics

    def evaluate_classification_model(
        self,
        model: Any,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_name: str = "model",
    ) -> Dict[str, float]:
        """Evaluate classification model.

        Args:
            model: Trained model
            X_test: Test features
            y_test: Test targets
            model_name: Name of model

        Returns:
            Dictionary of evaluation metrics
        """
        logger.info(f"Evaluating classification model: {model_name}")

        # Make predictions
        y_pred = model.predict(X_test)
        y_proba = None

        try:
            y_proba = model.predict_proba(X_test)[:, 1]
        except:
            pass

        # Calculate metrics
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        }

        # Log results
        logger.info(f"  Accuracy: {metrics['accuracy']:.3f}")
        logger.info(f"  Precision: {metrics['precision']:.3f}")
        logger.info(f"  Recall: {metrics['recall']:.3f}")
        logger.info(f"  F1: {metrics['f1']:.3f}")

        # Store results
        self.results[model_name] = {
            "type": "classification",
            "metrics": metrics,
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "timestamp": datetime.now().isoformat(),
        }

        return metrics

    def cross_validate(
        self,
        model: Any,
        X: np.ndarray,
        y: np.ndarray,
        model_type: str = "regression",
        cv: int = 5,
        time_series: bool = False,
    ) -> Dict[str, float]:
        """Perform cross-validation.

        Args:
            model: Model to evaluate
            X: Features
            y: Targets
            model_type: 'regression' or 'classification'
            cv: Number of folds
            time_series: Use time series split

        Returns:
            Dictionary of CV metrics
        """
        logger.info(f"Performing {cv}-fold cross-validation")

        # Choose CV strategy
        if time_series:
            cv_strategy = TimeSeriesSplit(n_splits=cv)
        else:
            cv_strategy = KFold(n_splits=cv, shuffle=True, random_state=42)

        # Choose scoring metric
        scoring = "neg_mean_absolute_error" if model_type == "regression" else "accuracy"

        # Perform CV
        scores = cross_val_score(model, X, y, cv=cv_strategy, scoring=scoring)

        if model_type == "regression":
            scores = -scores  # Convert to positive MAE

        metrics = {
            "mean": scores.mean(),
            "std": scores.std(),
            "min": scores.min(),
            "max": scores.max(),
        }

        logger.info(f"  Mean: {metrics['mean']:.3f} (+/- {metrics['std']:.3f})")

        return metrics

    def backtest_predictions(
        self,
        model: Any,
        data: pd.DataFrame,
        feature_cols: List[str],
        target_col: str,
        test_size: float = 0.2,
    ) -> pd.DataFrame:
        """Backtest model on historical data.

        Args:
            model: Trained model
            data: Historical data
            feature_cols: Feature column names
            target_col: Target column name
            test_size: Test set size

        Returns:
            DataFrame with predictions and actuals
        """
        logger.info("Backtesting model")

        # Split data
        split_idx = int(len(data) * (1 - test_size))
        train_data = data.iloc[:split_idx]
        test_data = data.iloc[split_idx:]

        # Prepare data
        X_train = train_data[feature_cols].values
        y_train = train_data[target_col].values
        X_test = test_data[feature_cols].values
        y_test = test_data[target_col].values

        # Fit model
        model.fit(X_train, y_train)

        # Make predictions
        y_pred = model.predict(X_test)

        # Create results DataFrame
        results = test_data.copy()
        results["actual"] = y_test
        results["predicted"] = y_pred
        results["error"] = results["actual"] - results["predicted"]
        results["abs_error"] = results["error"].abs()
        results["pct_error"] = (results["error"] / results["actual"]) * 100

        # Calculate metrics
        mae = results["abs_error"].mean()
        mape = results["pct_error"].abs().mean()

        logger.info(f"  Backtest MAE: {mae:.2f}")
        logger.info(f"  Backtest MAPE: {mape:.2f}%")

        return results

    def compare_models(
        self,
        models: Dict[str, Any],
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_type: str = "regression",
    ) -> pd.DataFrame:
        """Compare multiple models.

        Args:
            models: Dictionary of model name to model object
            X_test: Test features
            y_test: Test targets
            model_type: 'regression' or 'classification'

        Returns:
            DataFrame with comparison results
        """
        results = []

        for name, model in models.items():
            if model_type == "regression":
                metrics = self.evaluate_regression_model(model, X_test, y_test, name)
            else:
                metrics = self.evaluate_classification_model(model, X_test, y_test, name)

            metrics["model"] = name
            results.append(metrics)

        df = pd.DataFrame(results)
        df = df.set_index("model")

        # Log comparison
        logger.info("\nModel Comparison:")
        logger.info(df.to_string())

        return df

    def feature_importance(
        self, model: Any, feature_names: List[str], top_n: int = 20
    ) -> pd.DataFrame:
        """Extract and plot feature importance.

        Args:
            model: Trained model with feature_importances_ attribute
            feature_names: List of feature names
            top_n: Number of top features to show

        Returns:
            DataFrame with feature importance
        """
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_[0])
        else:
            logger.warning("Model does not have feature importance")
            return pd.DataFrame()

        # Create DataFrame
        df = pd.DataFrame({"feature": feature_names, "importance": importances})
        df = df.sort_values("importance", ascending=False).head(top_n)

        # Plot
        plt.figure(figsize=(10, 6))
        sns.barplot(data=df, x="importance", y="feature")
        plt.title("Feature Importance")
        plt.tight_layout()

        # Save plot
        plot_path = self.output_dir / "feature_importance.png"
        plt.savefig(plot_path)
        plt.close()

        logger.info(f"Feature importance plot saved to {plot_path}")

        return df

    def save_evaluation_report(self, model_name: str) -> str:
        """Save evaluation report to file.

        Args:
            model_name: Name of model

        Returns:
            Path to saved report
        """
        if model_name not in self.results:
            logger.warning(f"No results found for {model_name}")
            return ""

        # Create report
        report = {
            "model_name": model_name,
            "evaluation": self.results[model_name],
            "generated_at": datetime.now().isoformat(),
        }

        # Save to file
        report_path = self.output_dir / f"{model_name}_evaluation.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)

        logger.info(f"Evaluation report saved to {report_path}")

        return str(report_path)

    def generate_summary_report(self) -> str:
        """Generate summary report of all evaluations.

        Returns:
            Path to summary report
        """
        summary = {
            "total_models_evaluated": len(self.results),
            "evaluations": self.results,
            "generated_at": datetime.now().isoformat(),
        }

        # Save summary
        summary_path = self.output_dir / "evaluation_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        logger.info(f"Summary report saved to {summary_path}")

        return str(summary_path)

    def _calculate_mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Absolute Percentage Error.

        Args:
            y_true: True values
            y_pred: Predicted values

        Returns:
            MAPE as percentage
        """
        nonzero = y_true != 0
        return np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100


class ModelComparator:
    """Compare and rank multiple models."""

    def __init__(self):
        """Initialize comparator."""
        self.evaluator = ModelEvaluator()
        self.comparison_results = {}

    def run_model_comparison(
        self,
        models: Dict[str, Any],
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        model_type: str = "regression",
    ) -> pd.DataFrame:
        """Run comprehensive model comparison.

        Args:
            models: Dictionary of model name to model object
            X_train: Training features
            y_train: Training targets
            X_test: Test features
            y_test: Test targets
            model_type: 'regression' or 'classification'

        Returns:
            DataFrame with comparison results
        """
        results = []

        for name, model in models.items():
            logger.info(f"\nEvaluating {name}...")

            # Train model
            model.fit(X_train, y_train)

            # Evaluate
            if model_type == "regression":
                metrics = self.evaluator.evaluate_regression_model(
                    model, X_test, y_test, name
                )
            else:
                metrics = self.evaluator.evaluate_classification_model(
                    model, X_test, y_test, name
                )

            # Cross-validation
            cv_metrics = self.evaluator.cross_validate(
                model, X_train, y_train, model_type, cv=5
            )

            # Combine results
            result = {
                "model": name,
                **metrics,
                "cv_mean": cv_metrics["mean"],
                "cv_std": cv_metrics["std"],
            }

            results.append(result)

        df = pd.DataFrame(results)
        df = df.sort_values("mae" if model_type == "regression" else "accuracy")

        # Save comparison
        self.comparison_results[model_type] = df

        return df

    def rank_models(self, model_type: str = "regression") -> List[str]:
        """Rank models by performance.

        Args:
            model_type: 'regression' or 'classification'

        Returns:
            List of model names ranked by performance
        """
        if model_type not in self.comparison_results:
            logger.warning(f"No comparison results for {model_type}")
            return []

        df = self.comparison_results[model_type]

        if model_type == "regression":
            return df.index.tolist()
        else:
            return df.sort_values("accuracy", ascending=False).index.tolist()

    def get_best_model(
        self, model_type: str = "regression"
    ) -> Tuple[str, Dict[str, float]]:
        """Get best performing model.

        Args:
            model_type: 'regression' or 'classification'

        Returns:
            Tuple of (model_name, metrics)
        """
        if model_type not in self.comparison_results:
            logger.warning(f"No comparison results for {model_type}")
            return None, None

        df = self.comparison_results[model_type]

        if model_type == "regression":
            best_model = df.iloc[0]
        else:
            df = df.sort_values("accuracy", ascending=False)
            best_model = df.iloc[0]

        return best_model["model"], best_model.to_dict()


def main():
    """Example usage of evaluation framework."""
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split
    import pandas as pd

    # Generate sample data
    np.random.seed(42)
    n_samples = 1000

    X = np.random.randn(n_samples, 10)
    y = X[:, 0] * 10 + X[:, 1] * 5 + np.random.randn(n_samples) * 2

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Define models
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    # Initialize evaluator
    evaluator = ModelEvaluator()

    # Compare models
    comparison_df = evaluator.compare_models(models, X_test, y_test, "regression")

    print("\nModel Comparison:")
    print(comparison_df)

    # Feature importance
    best_model = models["Random Forest"]
    best_model.fit(X_train, y_train)

    feature_names = [f"feature_{i}" for i in range(10)]
    importance_df = evaluator.feature_importance(best_model, feature_names)

    print("\nFeature Importance:")
    print(importance_df.head(10))

    # Generate summary report
    evaluator.generate_summary_report()

    print("\n✓ Evaluation complete!")


if __name__ == "__main__":
    main()
