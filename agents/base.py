"""Base agent class for all analysis agents."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from features.schemas import MatchInput, FeatureVector


class BaseAgent(ABC):
    """Base class for all analysis agents."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize agent with configuration.

        Args:
            config: Agent-specific configuration
        """
        self.config = config or {}
        self.name = self.__class__.__name__

    @abstractmethod
    def analyze(self, input_data: MatchInput) -> Dict[str, Any]:
        """Analyze input data and extract features.

        Args:
            input_data: Match input data

        Returns:
            Dictionary of extracted features
        """
        pass

    def validate_input(self, input_data: MatchInput) -> bool:
        """Validate input data.

        Args:
            input_data: Match input data

        Returns:
            True if valid
        """
        return True

    def get_config(self) -> Dict[str, Any]:
        """Get agent configuration.

        Returns:
            Configuration dictionary
        """
        return self.config

    def update_config(self, **kwargs) -> None:
        """Update agent configuration.

        Args:
            **kwargs: Configuration key-value pairs
        """
        self.config.update(kwargs)
