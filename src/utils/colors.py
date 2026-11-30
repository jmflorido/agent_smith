"""ANSI escape color definitions for console and logger formatting."""

from enum import Enum


class Colors(str, Enum):
    """ANSI escape codes used by CLI outputs and logs."""

    RESET = "\033[0m"
    BLACK = "\033[30m"
    RED = "\033[31m"
    RED_LIGHT = "\033[91m"
    GREY = "\033[90m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"
    BOLD = "\033[1m"
    BOLD_LIGHT = "\033[2m"
    PURPLE = "\033[38;5;128m"
    BROWN = "\033[38;5;130m"
    ORANGE = "\033[38;5;208m"
    MAROON = "\033[38;5;52m"
    GOLD = "\033[38;5;220m"
    DARKRED = "\033[38;5;88m"
    CRIMSON = "\033[38;5;197m"
    VIOLET = "\033[38;5;93m"

    def __str__(self) -> str:
        """Returns the raw ANSI escape string value.

        Returns:
            ANSI escape sequence string.
        """
        return self.value
