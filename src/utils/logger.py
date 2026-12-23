"""Logging configuration and color-coded console formatter."""

import logging
import sys

from utils.colors import Colors


class _ColorFormatter(logging.Formatter):
    """Custom logging formatter that applies ANSI color codes by log level."""

    _styles = {
        "DEBUG": Colors.GREY.value,
        "INFO": Colors.RESET.value,
        "WARNING": Colors.YELLOW.value,
        "ERROR": Colors.RED.value,
        "CRITICAL": Colors.RED_LIGHT.value + Colors.BOLD.value,
    }

    def format(self, record: logging.LogRecord) -> str:
        """Format the specified log record with ANSI color codes.

        Args:
            record: The log record to format.

        Returns:
            Formatted log message string wrapped with ANSI color escape codes.
        """
        start_style = _ColorFormatter._styles.get(
            record.levelname, Colors.RESET.value
        )
        end_style = Colors.RESET.value
        return f"{start_style}{super().format(record)}{end_style}"


def setup_logging(show_log: bool = False) -> None:
    """Configure root logger for console output.

    Args:
        show_log: If True, set logging level to DEBUG; otherwise set to INFO.
    """
    level = logging.DEBUG if show_log else logging.INFO

    logger = logging.getLogger()
    # avoid adding duplicate handlers if setup_logging is called multiple times
    if logger.handlers:
        logger.setLevel(level)
        return

    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(logging.DEBUG)
    formatter = _ColorFormatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s - "
        "%(funcName)s (%(lineno)d)",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(level)
