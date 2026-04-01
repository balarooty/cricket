"""
Complete example: Train and evaluate cricket prediction models
Demonstrates the full pipeline from data loading to model evaluation
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

from utils.data_preprocessor import DataPipeline
from utils.evaluator import ModelEvaluator, ModelComparator
from utils.metrics import MLOpsTracker, PerformanceTracker, setup_logging
from loguru import logger


def main():
    """Run complete training and evaluation pipeline."""

    # Setup logging
    setup_logging(log_level="INFO", log_file="logs/training.log")

    logger.info("="*70)
    logger.info("CRICKET PREDICTION MODEL - TRAINING & EVALUATION")
    logger.info("="*70)

    # Initialize MLOps tracker
    mlops = MLOpsTracker(experiment_name="cricket_prediction_training")

    # Start MLflow run
    mlops.start_run(run_name="baseline_models")

    try:
        # ========================================================================
        # 1. Data Loading & Preprocessing
        # ========================================================================
        logger.info("\n📊 STEP 1: Loading and preprocessing data...")

        # For this example, we'll use generated data
        # In production, load your scraped data
        np.random.seed(42)
        n_samples = 1000

        # Generate sample match data
        data = {
            "team1": np.random.choice(["CSK", "MI", "RCB", "KKR", "SRH"], n_samples),
            "team2": np.random.choice(["CSK", "MI", "RCB", "KKR", "SRH"], n_samples),
            "venue": np.random.choice([
                "Chennai", "Mumbai", "Bangalore", "Kolkata", "Hyderabad"
            ], n_samples),
            "team1_avg": np.random.uniform(25, 35, n_samples),
            "team2_avg": np.random.uniform(25, 35, n_samples),
            "team1_sr": np.random.uniform(120, 150, n_samples),
            "team2_sr": np.random.uniform(120, 150, n_samples),
            "team1_form": np.random.uniform(20, 40, n_samples),
            "team2_form": np.random.uniform(20, 40, n_samples),
            "pitch_batting": np.random.randint(0, 2, n_samples),
            "total_runs": np.random.randint(280, 420, n_samples),
        }

        df = pd.DataFrame(data)

        # Save to file
        df.to_csv("data/raw/training_data.csv", index=False)
        logger.info(f"✓ Generated {len(df)} samples")

        # ========================================================================
        # 2. Feature Engineering
        # ========================================================================
        logger.info("\n🔧 STEP 2: Engineering features...")

        # Create interaction features
        df["team_strength_diff"] = df["team1_avg"] - df["team2_avg"]
        df["team_sr_diff"] = df["team1_sr"] - df["team2_sr"]
        df["avg_team_score"] = (df["team1_avg"] + df["team2_avg"]) / 2

        # Log features
        feature_cols = [
            "team1_avg", "team2_avg", "team1_sr", "team2_sr",
            "team1_form", "team2_form", "pitch_batting",
            "team_strength_diff", "team_sr_diff", "avg_team_score"
        ]

        logger.info(f"✓ Created {len(feature_cols)} features")

        # Log dataset info
        mlops.log_dataset(df, "training_data")

        # ========================================================================
        # 3. Data Preprocessing
        # ========================================================================
        logger.info("\n🧹 STEP 3: Preprocessing data...")

        pipeline = DataPipeline(data_dir="data/raw")

        result = pipeline.run_pipeline(
            input_file="training_data.csv",
            target_col="total_runs",
            categorical_cols=["team1", "team2", "venue"],
            numeric_cols=feature_cols,
            test_size=0.2,
        )

        X_train = result["X_train"]
        X_test = result["X_test"]
        y_train = result["y_train"]
        y_test = result["y_test"]

        logger.info(f"✓ Train set: {len(X_train)}, Test set: {len(X_test)}")

        # Log cleaning report
        mlops.log_params(result["cleaning_report"])

        # ========================================================================
        # 4. Model Training
        # ========================================================================
        logger.info("\n🤖 STEP 4: Training models...")

        # Define models
        models = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42
            ),
            "Gradient Boosting": GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42
            ),
            "XGBoost": XGBRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                random_state=42
            ),
        }

        # Train models
        trained_models = {}
        for name, model in models.items():
            logger.info(f"  Training {name}...")
            model.fit(X_train, y_train)
            trained_models[name] = model
            logger.info(f"  ✓ {name} trained")

        # ========================================================================
        # 5. Model Evaluation
        # ========================================================================
        logger.info("\n📈 STEP 5: Evaluating models...")

        evaluator = ModelEvaluator()

        # Compare models
        comparison_df = evaluator.compare_models(
            trained_models, X_test.values, y_test.values, "regression"
        )

        logger.info("\n📊 Model Comparison Results:")
        logger.info(comparison_df.to_string())

        # Log metrics to MLflow
        for _, row in comparison_df.iterrows():
            model_name = row.name
            metrics_dict = row.drop("model").to_dict()
            mlops.log_metrics(metrics_dict)

        # Get best model
        best_model_name = comparison_df.index[0]
        best_model = trained_models[best_model_name]

        logger.info(f"\n🏆 Best Model: {best_model_name}")

        # Feature importance
        if hasattr(best_model, "feature_importances_"):
            importance_df = evaluator.feature_importance(
                best_model,
                feature_cols,
                top_n=10
            )
            logger.info("\n📊 Feature Importance:")
            logger.info(importance_df.to_string())

            # Save feature importance plot
            evaluator.save_evaluation_report(best_model_name)

        # ========================================================================
        # 6. Cross-Validation
        # ========================================================================
        logger.info("\n🔄 STEP 6: Cross-validation...")

        cv_results = {}
        for name, model in trained_models.items():
            logger.info(f"  CV for {name}...")
            cv_metrics = evaluator.cross_validate(
                model, X_train.values, y_train.values,
                model_type="regression", cv=5
            )
            cv_results[name] = cv_metrics
            logger.info(f"  CV MAE: {cv_metrics['mean']:.2f} (+/- {cv_metrics['std']:.2f})")

        # ========================================================================
        # 7. Save Best Model
        # ========================================================================
        logger.info("\n💾 STEP 7: Saving best model...")

        import joblib

        model_path = Path("models/best_model.pkl")
        model_path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(best_model, model_path)

        logger.info(f"✓ Model saved to {model_path}")

        # Log model to MLflow
        mlops.log_model(best_model, best_model_name)

        # ========================================================================
        # 8. Performance Tracking
        # ========================================================================
        logger.info("\n📊 STEP 8: Performance tracking...")

        perf_tracker = PerformanceTracker()

        # Log performance
        for _, row in comparison_df.iterrows():
            perf_tracker.log_performance(
                model_name=row.name,
                metrics=row.to_dict(),
            )

        # Save performance history
        perf_tracker.save_performance_history()

        # ========================================================================
        # 9. Summary
        # ========================================================================
        logger.info("\n" + "="*70)
        logger.info("TRAINING & EVALUATION SUMMARY")
        logger.info("="*70)

        logger.info(f"\n✓ Models trained: {len(trained_models)}")
        logger.info(f"✓ Best model: {best_model_name}")
        logger.info(f"✓ Test MAE: {comparison_df.loc[best_model_name, 'mae']:.2f}")
        logger.info(f"✓ Test R²: {comparison_df.loc[best_model_name, 'r2']:.3f}")

        logger.info("\n📁 Outputs:")
        logger.info(f"  - Model: {model_path}")
        logger.info(f"  - Feature importance: results/evaluations/")
        logger.info(f"  - Performance: results/performance/")
        logger.info(f"  - MLflow runs: mlruns/")

        # End MLflow run
        mlops.end_run(status="FINISHED")

        logger.info("\n✅ Training and evaluation completed successfully!")

        return {
            "best_model": best_model,
            "best_model_name": best_model_name,
            "metrics": comparison_df.loc[best_model_name].to_dict(),
            "feature_importance": importance_df if hasattr(best_model, "feature_importances_") else None,
        }

    except Exception as e:
        logger.error(f"❌ Error during training: {e}")
        import traceback
        traceback.print_exc()

        # End MLflow run with failure
        mlops.end_run(status="FAILED")
        raise


if __name__ == "__main__":
    result = main()

    print("\n🎉 Training Complete!")
    print(f"Best Model: {result['best_model_name']}")
    print(f"Metrics: {result['metrics']}")
