import logging
import sys
from pathlib import Path


def get_logger(name: str, log_file: str = "outputs/pipeline.log") -> logging.Logger:
    Path("outputs").mkdir(exist_ok=True)

    logger = logging.getLogger(name)
    if logger.handlers:   # Avoid duplicate handlers
        return logger

    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s | %(name)-20s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S"
    )

    # Console handler (INFO and above)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler (DEBUG and above)
    fh = logging.FileHandler(log_file, encoding='utf-8')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger