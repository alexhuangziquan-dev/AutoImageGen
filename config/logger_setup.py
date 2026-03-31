"""Logging configuration using loguru."""

import sys

from loguru import logger


class LoggerSetup:
    """Singleton logger configuration.

    Configures loguru with file and console handlers on first instantiation.
    Subsequent calls return the same instance without reconfiguring.
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        logger.remove()

        logger.add(
            "logs/app.log",
            rotation="10 MB",
            retention="10 days",
            compression="zip",
            level="INFO",
            format="{time:YYYY-MM-DD at HH:mm:ss} | {level} | {message}",
        )

        logger.add(
            sys.stdout,
            level="INFO",
            format="{time:YYYY-MM-DD at HH:mm:ss} | {level} | {message}",
            colorize=True,
        )

        self._initialized = True
