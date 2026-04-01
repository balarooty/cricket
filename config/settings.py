"""Configuration settings for cricket prediction agent."""

from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings."""

    # Application
    APP_NAME: str = "Cricket Prediction Agent"
    VERSION: str = "0.1.0"
    DEBUG: bool = False

    # API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_PREFIX: str = "/api/v1"

    # Data paths
    BASE_DIR: str = "."
    DATA_DIR: str = "data"
    RAW_DATA_DIR: str = "data/raw"
    PROCESSED_DATA_DIR: str = "data/processed"
    MODELS_DIR: str = "data/models"

    # Model settings
    MODEL_VERSION: str = "latest"
    MODEL_CACHE_SIZE: int = 5

    # Feature settings
    FORM_MATCHES: int = 5  # Matches for form calculation
    ROLLING_WINDOWS: list = [5, 10, 20]  # Rolling average windows

    # Prediction settings
    CONFIDENCE_INTERVAL: float = 0.95
    ENSEMBLE_METHOD: str = "weighted"  # weighted, voting, stacking

    # Caching
    CACHE_ENABLED: bool = True
    CACHE_TTL: int = 3600  # seconds
    REDIS_URL: Optional[str] = None

    # MLflow
    MLFLOW_TRACKING_URI: str = "mlruns"
    MLFLOW_EXPERIMENT_NAME: str = "cricket_predictions"

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "{time:YYYY-MM-DD HH:mm:ss} | {level} | {name} | {message}"

    # External APIs (for data fetching)
    API_TIMEOUT: int = 30
    MAX_RETRIES: int = 3

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
