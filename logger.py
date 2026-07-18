# -*- coding: utf-8 -*-
"""logger.py — simple logging wrapper for the FX options system."""

import logging
import sys
from pathlib import Path

LOG_DIR = Path(r"C:\prod\logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)


def get_logger(name: str, log_file: str = None) -> logging.Logger:
    """
    Return a logger that writes to stdout and (optionally) a file.
    Calling this multiple times with the same name returns the same logger.
    """
    logger = logging.getLogger(name)

    if logger.handlers:          # already configured
        return logger

    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    if log_file is None:
        from datetime import datetime
        log_file = LOG_DIR / f"fx_{datetime.now().strftime('%Y%m%d')}.log"
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    logger.propagate = False
    return logger
