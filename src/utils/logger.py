"""Multi-tier logging system outputting to both console and log files."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from src.utils.system_env import resolve_path


def get_logger(
    name: str = "co3029",
    log_file: str | Path = "logs/pipeline.log",
    level: int | str = logging.INFO,
) -> logging.Logger:
    """Configure and return a multi-tier logger (Console + UTF-8 File)."""
    logger = logging.getLogger(name)
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(level)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    try:
        full_log_path = resolve_path(log_file)
        full_log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(full_log_path, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception:
        pass

    logger.propagate = False
    return logger
