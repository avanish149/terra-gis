"""
utils/logger.py
Project-wide structured logger built on loguru.
"""
import sys
from pathlib import Path
from loguru import logger


def get_logger(name: str = "lulc", log_dir: str = "logs", level: str = "INFO"):
    """
    Return a configured loguru logger that writes to both console and a
    rotating file under ``log_dir``.

    Parameters
    ----------
    name : str
        Logical name embedded in every log record.
    log_dir : str
        Directory that will receive ``<name>.log``.
    level : str
        Minimum severity level (DEBUG / INFO / WARNING / ERROR).

    Returns
    -------
    loguru.logger
        Bound logger instance.
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    log_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        f"<cyan>{name}</cyan> | "
        "<level>{message}</level>"
    )

    # Remove default sink and add custom ones
    logger.remove()
    logger.add(sys.stderr, format=log_format, level=level, colorize=True)
    logger.add(
        Path(log_dir) / f"{name}.log",
        format=log_format,
        level=level,
        rotation="50 MB",
        retention="30 days",
        compression="zip",
    )

    return logger.bind(module=name)
