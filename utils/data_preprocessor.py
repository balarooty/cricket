"""
Data ingestion and preprocessing utilities
Handles data loading, cleaning, feature engineering, and preparation for ML
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
from loguru import logger
import json
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
import re


class DataIngestion:
    """Handle data ingestion from various sources."""

    def __init__(self, data_dir: str = "data/raw"):
        """Initialize data ingestion.

        Args:
            data_dir: Directory containing raw data files
        """
        self.data_dir = Path(data_dir)
        logger.info("DataIngestion initialized")

    def load_csv(
        self, filename: str, **kwargs
    ) -> pd.DataFrame:
        """Load data from CSV file.

        Args:
            filename: Name of CSV file
            **kwargs: Additional arguments for pd.read_csv

        Returns:
            DataFrame with loaded data
        """
        file_path = self.data_dir / filename

        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            return pd.DataFrame()

        try:
            df = pd.read_csv(file_path, **kwargs)
            logger.info(f"Loaded {len(df)} records from {filename}")
            return df
        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            return pd.DataFrame()

    def load_multiple_csv(self, file_pattern: str) -> Dict[str, pd.DataFrame]:
        """Load multiple CSV files matching pattern.

        Args:
            file_pattern: Pattern to match files (e.g., "*.csv")

        Returns:
            Dictionary of filename to DataFrame
        """
        data = {}

        for file_path in self.data_dir.glob(file_pattern):
            try:
                df = pd.read_csv(file_path)
                data[file_path.name] = df
                logger.info(f"Loaded {len(df)} records from {file_path.name}")
            except Exception as e:
                logger.warning(f"Could not load {file_path.name}: {e}")

        return data

    def load_json(self, filename: str) -> Dict[str, Any]:
        """Load data from JSON file.

        Args:
            filename: Name of JSON file

        Returns:
            Dictionary with loaded data
        """
        file_path = self.data_dir / filename

        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            return {}

        try:
            with open(file_path, "r") as f:
                data = json.load(f)
            logger.info(f"Loaded JSON from {filename}")
            return data
        except Exception as e:
            logger.error(f"Error loading JSON: {e}")
            return {}

    def scrape_to_dataframe(self, scraper_output: Dict[str, Any]) -> pd.DataFrame:
        """Convert scraper output to DataFrame.

        Args:
            scraper_output: Output from scraper

        Returns:
            DataFrame with scraped data
        """
        try:
            df = pd.DataFrame(scraper_output)
            logger.info(f"Converted scraper output to DataFrame: {len(df)} records")
            return df
        except Exception as e:
            logger.error(f"Error converting to DataFrame: {e}")
            return pd.DataFrame()

    def merge_dataframes(
        self,
        dfs: List[pd.DataFrame],
        merge_keys: List[str],
        how: str = "outer"
    ) -> pd.DataFrame:
        """Merge multiple DataFrames.

        Args:
            dfs: List of DataFrames to merge
            merge_keys: Keys to merge on
            how: Type of merge (inner, outer, left, right)

        Returns:
            Merged DataFrame
        """
        if not dfs:
            logger.warning("No DataFrames to merge")
            return pd.DataFrame()

        result = dfs[0]

        for df in dfs[1:]:
            result = pd.merge(result, df, on=merge_keys, how=how)

        logger.info(f"Merged {len(dfs)} DataFrames: {len(result)} records")
        return result


class DataCleaner:
    """Clean and preprocess data."""

    def __init__(self):
        """Initialize data cleaner."""
        self.cleaning_report = {}
        logger.info("DataCleaner initialized")

    def handle_missing_values(
        self,
        df: pd.DataFrame,
        numeric_strategy: str = "mean",
        categorical_strategy: str = "mode",
    ) -> pd.DataFrame:
        """Handle missing values in DataFrame.

        Args:
            df: Input DataFrame
            numeric_strategy: Strategy for numeric columns ('mean', 'median', 'drop')
            categorical_strategy: Strategy for categorical columns ('mode', 'constant', 'drop')

        Returns:
            Cleaned DataFrame
        """
        df_clean = df.copy()
        missing_before = df_clean.isnull().sum().sum()

        logger.info(f"Missing values before cleaning: {missing_before}")

        # Numeric columns
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            if df_clean[col].isnull().sum() > 0:
                if numeric_strategy == "mean":
                    df_clean[col].fillna(df_clean[col].mean(), inplace=True)
                elif numeric_strategy == "median":
                    df_clean[col].fillna(df_clean[col].median(), inplace=True)
                elif numeric_strategy == "drop":
                    df_clean.dropna(subset=[col], inplace=True)

        # Categorical columns
        categorical_cols = df_clean.select_dtypes(include=["object"]).columns

        for col in categorical_cols:
            if df_clean[col].isnull().sum() > 0:
                if categorical_strategy == "mode":
                    mode_val = df_clean[col].mode()[0] if not df_clean[col].mode().empty else "Unknown"
                    df_clean[col].fillna(mode_val, inplace=True)
                elif categorical_strategy == "constant":
                    df_clean[col].fillna("Unknown", inplace=True)
                elif categorical_strategy == "drop":
                    df_clean.dropna(subset=[col], inplace=True)

        missing_after = df_clean.isnull().sum().sum()

        logger.info(f"Missing values after cleaning: {missing_after}")
        logger.info(f"Removed {missing_before - missing_after} missing values")

        self.cleaning_report["missing_values"] = {
            "before": int(missing_before),
            "after": int(missing_after),
            "removed": int(missing_before - missing_after),
        }

        return df_clean

    def remove_duplicates(
        self, df: pd.DataFrame, subset: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Remove duplicate rows.

        Args:
            df: Input DataFrame
            subset: Columns to consider for duplicates (None = all columns)

        Returns:
            DataFrame with duplicates removed
        """
        before = len(df)
        df_clean = df.drop_duplicates(subset=subset)
        after = len(df_clean)

        removed = before - after
        logger.info(f"Removed {removed} duplicate rows")

        self.cleaning_report["duplicates"] = {"before": before, "after": after, "removed": removed}

        return df_clean

    def remove_outliers(
        self, df: pd.DataFrame, columns: List[str], method: str = "iqr", threshold: float = 3.0
    ) -> pd.DataFrame:
        """Remove outliers from specified columns.

        Args:
            df: Input DataFrame
            columns: Columns to check for outliers
            method: Method to use ('iqr' or 'zscore')
            threshold: Threshold for outlier detection

        Returns:
            DataFrame with outliers removed
        """
        df_clean = df.copy()
        before = len(df_clean)

        for col in columns:
            if col not in df_clean.columns:
                continue

            if method == "iqr":
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]

            elif method == "zscore":
                z_scores = np.abs((df_clean[col] - df_clean[col].mean()) / df_clean[col].std())
                df_clean = df_clean[z_scores < threshold]

        after = len(df_clean)
        removed = before - after

        logger.info(f"Removed {removed} outliers using {method} method")

        self.cleaning_report["outliers"] = {
            "method": method,
            "threshold": threshold,
            "before": before,
            "after": after,
            "removed": removed,
        }

        return df_clean

    def standardize_text_columns(
        self, df: pd.DataFrame, columns: List[str]
    ) -> pd.DataFrame:
        """Standardize text columns.

        Args:
            df: Input DataFrame
            columns: Text columns to standardize

        Returns:
            DataFrame with standardized text
        """
        df_clean = df.copy()

        for col in columns:
            if col in df_clean.columns:
                df_clean[col] = df_clean[col].astype(str).str.strip().str.upper()

        logger.info(f"Standardized {len(columns)} text columns")

        return df_clean

    def get_cleaning_report(self) -> Dict[str, Any]:
        """Get cleaning report.

        Returns:
            Dictionary with cleaning statistics
        """
        return self.cleaning_report


class FeatureEngineer:
    """Engineer features for machine learning."""

    def __init__(self):
        """Initialize feature engineer."""
        self.scalers = {}
        self.encoders = {}
        logger.info("FeatureEngineer initialized")

    def create_rolling_features(
        self, df: pd.DataFrame, group_col: str, value_col: str, windows: List[int] = [5, 10]
    ) -> pd.DataFrame:
        """Create rolling average features.

        Args:
            df: Input DataFrame
            group_col: Column to group by
            value_col: Column to calculate rolling stats for
            windows: List of window sizes

        Returns:
            DataFrame with rolling features
        """
        df_fe = df.copy()

        for window in windows:
            rolling_col = f"{value_col}_rolling_{window}"
            df_fe[rolling_col] = (
                df_fe.groupby(group_col)[value_col]
                .transform(lambda x: x.rolling(window, min_periods=1).mean())
            )

        logger.info(f"Created rolling features for windows: {windows}")

        return df_fe

    def create_interaction_features(
        self, df: pd.DataFrame, feature_pairs: List[Tuple[str, str]]
    ) -> pd.DataFrame:
        """Create interaction features.

        Args:
            df: Input DataFrame
            feature_pairs: List of tuples of feature pairs to multiply

        Returns:
            DataFrame with interaction features
        """
        df_fe = df.copy()

        for feat1, feat2 in feature_pairs:
            if feat1 in df_fe.columns and feat2 in df_fe.columns:
                interaction_col = f"{feat1}_x_{feat2}"
                df_fe[interaction_col] = df_fe[feat1] * df_fe[feat2]

        logger.info(f"Created {len(feature_pairs)} interaction features")

        return df_fe

    def encode_categorical(
        self, df: pd.DataFrame, columns: List[str], method: str = "label"
    ) -> pd.DataFrame:
        """Encode categorical variables.

        Args:
            df: Input DataFrame
            columns: Categorical columns to encode
            method: Encoding method ('label' or 'onehot')

        Returns:
            DataFrame with encoded categorical variables
        """
        df_fe = df.copy()

        for col in columns:
            if col not in df_fe.columns:
                continue

            if method == "label":
                if col not in self.encoders:
                    self.encoders[col] = LabelEncoder()
                    df_fe[col] = self.encoders[col].fit_transform(df_fe[col].astype(str))
                else:
                    df_fe[col] = self.encoders[col].transform(df_fe[col].astype(str))

            elif method == "onehot":
                dummies = pd.get_dummies(df_fe[col], prefix=col)
                df_fe = pd.concat([df_fe, dummies], axis=1)
                df_fe = df_fe.drop(col, axis=1)

        logger.info(f"Encoded {len(columns)} categorical columns using {method}")

        return df_fe

    def scale_features(
        self, df: pd.DataFrame, columns: List[str], method: str = "standard"
    ) -> pd.DataFrame:
        """Scale numerical features.

        Args:
            df: Input DataFrame
            columns: Columns to scale
            method: Scaling method ('standard' or 'minmax')

        Returns:
            DataFrame with scaled features
        """
        df_fe = df.copy()

        if method == "standard":
            scaler = StandardScaler()
        elif method == "minmax":
            scaler = MinMaxScaler()
        else:
            logger.warning(f"Unknown scaling method: {method}")
            return df_fe

        for col in columns:
            if col in df_fe.columns:
                scaler_key = f"{col}_{method}"
                if scaler_key not in self.scalers:
                    self.scalers[scaler_key] = scaler
                    df_fe[col] = scaler.fit_transform(df_fe[[col]])
                else:
                    df_fe[col] = scaler.transform(df_fe[[col]])

        logger.info(f"Scaled {len(columns)} columns using {method}")

        return df_fe

    def split_features_target(
        self, df: pd.DataFrame, target_col: str, drop_cols: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Split features and target.

        Args:
            df: Input DataFrame
            target_col: Target column name
            drop_cols: Columns to drop from features

        Returns:
            Tuple of (features DataFrame, target Series)
        """
        if drop_cols is None:
            drop_cols = []

        if target_col not in df.columns:
            logger.error(f"Target column not found: {target_col}")
            return pd.DataFrame(), pd.Series()

        X = df.drop(columns=[target_col] + drop_cols)
        y = df[target_col]

        logger.info(f"Features: {X.shape[1]}, Target: {y.name}")

        return X, y

    def train_test_split(
        self, X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42
    ) -> Tuple:
        """Split data into train and test sets.

        Args:
            X: Features
            y: Target
            test_size: Proportion of test set
            random_state: Random seed

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        logger.info(f"Train set: {len(X_train)}, Test set: {len(X_test)}")

        return X_train, X_test, y_train, y_test

    def save_preprocessors(self, output_dir: str = "models/preprocessors"):
        """Save fitted scalers and encoders.

        Args:
            output_dir: Directory to save preprocessors
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        import joblib

        # Save scalers
        if self.scalers:
            joblib.dump(self.scalers, output_path / "scalers.pkl")

        # Save encoders
        if self.encoders:
            joblib.dump(self.encoders, output_path / "encoders.pkl")

        logger.info(f"Saved preprocessors to {output_path}")

    def load_preprocessors(self, input_dir: str = "models/preprocessors"):
        """Load fitted scalers and encoders.

        Args:
            input_dir: Directory containing preprocessors
        """
        input_path = Path(input_dir)

        import joblib

        # Load scalers
        scaler_file = input_path / "scalers.pkl"
        if scaler_file.exists():
            self.scalers = joblib.load(scaler_file)

        # Load encoders
        encoder_file = input_path / "encoders.pkl"
        if encoder_file.exists():
            self.encoders = joblib.load(encoder_file)

        logger.info(f"Loaded preprocessors from {input_path}")


class DataPipeline:
    """Complete data preprocessing pipeline."""

    def __init__(self, data_dir: str = "data/raw"):
        """Initialize data pipeline.

        Args:
            data_dir: Directory containing raw data
        """
        self.ingestion = DataIngestion(data_dir)
        self.cleaner = DataCleaner()
        self.engineer = FeatureEngineer()
        logger.info("DataPipeline initialized")

    def run_pipeline(
        self,
        input_file: str,
        target_col: str,
        categorical_cols: List[str],
        numeric_cols: List[str],
        test_size: float = 0.2,
    ) -> Dict[str, Any]:
        """Run complete preprocessing pipeline.

        Args:
            input_file: Input CSV filename
            target_col: Target column name
            categorical_cols: Categorical column names
            numeric_cols: Numeric column names
            test_size: Test set proportion

        Returns:
            Dictionary with processed data and metadata
        """
        logger.info("Running data preprocessing pipeline")

        # Load data
        df = self.ingestion.load_csv(input_file)

        if df.empty:
            logger.error("No data loaded")
            return {}

        # Clean data
        df = self.cleaner.handle_missing_values(df)
        df = self.cleaner.remove_duplicates(df)
        df = self.cleaner.standardize_text_columns(df, categorical_cols)

        # Engineer features
        df = self.engineer.encode_categorical(df, categorical_cols, method="label")
        df = self.engineer.scale_features(df, numeric_cols, method="standard")

        # Split features and target
        X, y = self.engineer.split_features_target(df, target_col)

        # Train/test split
        X_train, X_test, y_train, y_test = self.engineer.train_test_split(
            X, y, test_size=test_size
        )

        # Save preprocessors
        self.engineer.save_preprocessors()

        # Get cleaning report
        cleaning_report = self.cleaner.get_cleaning_report()

        result = {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "feature_names": X.columns.tolist(),
            "cleaning_report": cleaning_report,
        }

        logger.info("Pipeline completed successfully")

        return result


def main():
    """Example usage of data preprocessing utilities."""
    # Create sample data
    np.random.seed(42)
    n_samples = 1000

    data = {
        "team1": np.random.choice(["CSK", "MI", "RCB", "KKR"], n_samples),
        "team2": np.random.choice(["CSK", "MI", "RCB", "KKR"], n_samples),
        "venue": np.random.choice(["Chennai", "Mumbai", "Bangalore", "Kolkata"], n_samples),
        "team1_avg": np.random.uniform(25, 35, n_samples),
        "team2_avg": np.random.uniform(25, 35, n_samples),
        "total_runs": np.random.randint(120, 220, n_samples),
    }

    df = pd.DataFrame(data)

    # Save sample data
    df.to_csv("data/raw/sample_matches.csv", index=False)

    # Run pipeline
    pipeline = DataPipeline()

    result = pipeline.run_pipeline(
        input_file="sample_matches.csv",
        target_col="total_runs",
        categorical_cols=["team1", "team2", "venue"],
        numeric_cols=["team1_avg", "team2_avg"],
        test_size=0.2,
    )

    print(f"Train set size: {len(result['X_train'])}")
    print(f"Test set size: {len(result['X_test'])}")
    print(f"Features: {result['feature_names']}")
    print(f"Cleaning report: {result['cleaning_report']}")

    print("\n✓ Data preprocessing complete!")


if __name__ == "__main__":
    main()
