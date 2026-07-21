"""Structured logging setup shared across the project.

Every module that needs to log should call :func:`get_logger` with its
``__name__`` rather than constructing a logger ad hoc, so log formatting
and (optionally) file output stay consistent across the whole codebase.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(
    name: str,
    level: str = "INFO",
    log_file: Optional[Union[str, Path]] = None,
) -> logging.Logger:
    """Return a configured logger, creating handlers only once per name.

    Calling this repeatedly with the same ``name`` returns the same
    underlying logger without duplicating handlers (which would otherwise
    cause each log line to print multiple times).

    Args:
        name: Logger name, conventionally the calling module's ``__name__``.
        level: Logging level name, e.g. "DEBUG", "INFO", "WARNING", "ERROR".
        log_file: Optional path to also write log output to a file, in
            addition to the console. Parent directories are created if
            they do not exist.

    Returns:
        A configured :class:`logging.Logger` instance.

    Raises:
        ValueError: If ``level`` is not a recognized logging level name.
    """
    logger = logging.getLogger(name)

    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid logging level: {level!r}")
    logger.setLevel(numeric_level)

    # Avoid attaching duplicate handlers if this logger was already configured
    # (e.g. because get_logger was called again for the same module name).
    if logger.handlers:
        return logger

    formatter = logging.Formatter(fmt=_DEFAULT_FORMAT, datefmt=_DEFAULT_DATE_FORMAT)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger
