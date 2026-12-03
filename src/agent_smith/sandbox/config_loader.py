import json
from pathlib import Path
from typing import Union

from pydantic import ValidationError

from src.agent_smith.models.sandbox_config import SandboxConfig


class SandboxConfigError(ValueError):
    """Raised when the sandbox configuration file is missing or invalid."""


def load_sandbox_config(
    config_path: Union[str, Path, None] = None,
) -> SandboxConfig:
    """Load and validate a SandboxConfig from a JSON file path.

    If `config_path` is None, returns a `SandboxConfig` with default values.
    Raises `SandboxConfigError` with a clear, human-readable message if the
    file does not exist, contains malformed JSON, or fails Pydantic validation.
    """
    if config_path is None:
        return SandboxConfig()

    path = Path(config_path)
    if not path.exists():
        # Fallback check inside configs/ if a bare filename was given
        alt_path = Path("configs") / path
        if alt_path.exists():
            path = alt_path
        else:
            raise SandboxConfigError(
                f"Sandbox config file not found: '{config_path}'"
            )

    if not path.is_file():
        raise SandboxConfigError(
            f"Sandbox config path is not a file: '{path}'"
        )

    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SandboxConfigError(
            f"Could not read sandbox config file '{path}': {exc}"
        ) from exc

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise SandboxConfigError(
            f"Invalid JSON syntax in '{path}' "
            f"(line {exc.lineno}, column {exc.colno}): {exc.msg}"
        ) from exc

    if not isinstance(data, dict):
        raise SandboxConfigError(
            f"Invalid sandbox configuration in '{path}': "
            "expected a JSON object at top level."
        )

    try:
        return SandboxConfig.model_validate(data)
    except ValidationError as exc:
        details = []
        for err in exc.errors():
            loc = ".".join(str(part) for part in err.get("loc", ()))
            msg = err.get("msg", "validation error")
            details.append(f"  - {loc}: {msg}")
        formatted_errors = "\n".join(details)
        raise SandboxConfigError(
            f"Invalid sandbox configuration in '{path}':\n{formatted_errors}"
        ) from exc
