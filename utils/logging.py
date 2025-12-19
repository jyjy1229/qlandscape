# qlandscape/utils/logging.py

import logging
from typing import Optional


def setup_logger(
    name: str = "qlandscape",
    level: int = logging.INFO,
    fmt: str = "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
) -> logging.Logger:
    """
    Configure and return a logger with a simple console handler.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(level)
        formatter = logging.Formatter(fmt)
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger
