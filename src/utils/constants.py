"""Centralized immutable constants for Agent Smith."""

from typing import Any, Final, NoReturn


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

    MODELS_PATH: Final[str] = "configs/llm_models.json"

    SYSTEM_PROMPT: Final[str] = (
        """You are an assistan the fix issues writting Python code..

Answer ALWAYS following this SPECIFIC format:

Thought: What you are going to do
Code:
```````````python
your code here
``````````<end_code>
Observation: The return of code execution

Example:

Thought: I am going to calculate the result of multiplying 3 times 4.
Code:
`````````python
print(3 * 4)
````````<end_code>
Observation: 12

Thought: The result is 12, I have the answer.
Code:
```````python
final_answer(12)
``````<end_code>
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
