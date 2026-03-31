"""Application configuration loaded from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv

from .logger_setup import LoggerSetup


class Config:
    """Singleton configuration holder.

    Loads API credentials and model settings from a .env file located in
    the config directory. Only initializes once; subsequent instantiations
    return the cached instance.

    Args:
        env_path: Filename of the .env file relative to the config directory.
    """

    _instance = None

    def __new__(cls, env_path: str = ".env_pro_aiskt"):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, env_path: str = ".env_pro_aiskt"):
        if self._initialized:
            return
        self._initialized = True
        LoggerSetup()
        self._load_config(env_path)

    def _load_config(self, env_path: str) -> None:
        """Loads environment variables from the specified .env file.

        Args:
            env_path: Filename of the .env file relative to the config directory.

        Raises:
            AssertionError: If the .env file does not exist.
            EnvironmentError: If the .env file fails to load or required
                variables are missing.
        """
        env_file: Path = Path(__file__).parent / env_path
        assert env_file.exists(), f"Environment config file not found: {env_file}"
        if not load_dotenv(dotenv_path=env_file):
            raise EnvironmentError("Failed to load .env file")

        self.api_key = os.getenv("OPENAI_API_KEY")
        self.base_url = os.getenv("OPENAI_BASE_URL")
        self.model_name = os.getenv("OPENAI_MODEL_NAME")

        if not self.api_key or not self.base_url:
            raise EnvironmentError(
                "API key or base URL not found in environment variables"
            )

    def get_config(self) -> dict:
        """Returns the LLM client configuration dictionary."""
        return {
            "model_name": self.model_name,
            "api_key": self.api_key,
            "base_url": self.base_url,
            "timeout": 300,
            "max_retries": 3,
            "frequency_penalty": 1,
            "presence_penalty": 0,
        }
