"""Centralized immutable constants for Agent Smith."""

from pathlib import Path
from typing import Any, Final, NoReturn


def _find_project_root(marker: str = "pyproject.toml") -> Path:
    """Return the closest parent directory that contains `marker`."""
    here = Path(__file__).resolve()
    for directory in here.parents:
        if (directory / marker).exists():
            return directory
    raise FileNotFoundError(f"No '{marker}' found above {here}")


class _ImmutableConstantsMeta(type):
    """Metaclass that prevents modifying or deleting class constants."""

    def __setattr__(cls, name: str, value: Any) -> NoReturn:
        raise AttributeError(
            f"Cannot modify constant '{cls.__name__}.{name}': "
            "constants are immutable."
        )

    def __delattr__(cls, name: str) -> NoReturn:
        raise AttributeError(
            f"Cannot delete constant '{cls.__name__}.{name}': "
            "constants are immutable."
        )


class Constants(metaclass=_ImmutableConstantsMeta):
    """Read-only namespace holding project-wide constants."""

    def __init__(self) -> None:
        raise TypeError("Constants class cannot be instantiated.")

    PROJECT_ROOT: Final[Path] = _find_project_root()

    MODELS_PATH: Final[Path] = PROJECT_ROOT / "configs" / "models.json"

    COOLDOWN_LLM_PATH: Final[Path] = (
        PROJECT_ROOT / ".cache" / "llm_cooldowns.json"
    )

    SYSTEM_PROMPT: Final[str] = (
        """You are an assistant that fixes issues writting Python code.
    Answer ALWAYS following this SPECIFIC format:
    Thought: What you are going to do
    <code>:
    ```python
    your code here
    ```<end_code>
    <Observation>: The return of code execution
    Example:

    Thought: I am going to calculate the result of multiplying 3 times 4.
    <code>:
    ```python
    print(3 * 4)
    ```<end_code>

    <Observation>: 12
    Thought: The result is 12, I have the answer.

    <code>:
    ```python
    final_answer(12)
    ```<end_code>
    """
    )

    ALLOWED_OUTPUT_EXTS: Final[tuple[str, ...]] = (
        ".json",
        ".txt",
        ".md",
        ".log",
        ".py",
        ".diff",
        ".patch",
    )

    MAX_ROUNDS_GEN: Final[int] = 3
    MAX_TOKENS_LOOP: Final[int] = 3000
    DEFAULT_COOLDOWN_S: Final[float] = 60.0
    MAX_COOLDOWN_S: Final[float] = 24 * 3600.0
    MAX_BACKOFF_S: Final[float] = 12
    TOKENS_INCREASE: Final[float] = 1.3
