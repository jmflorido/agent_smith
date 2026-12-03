from pathlib import Path
from typing import Union

from pydantic import ValidationError

from src.agent_smith.models.sandbox_config import SandboxConfig
from src.utils.files_utils import FilesUtils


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

    data = FilesUtils().open_files(
        path, alt_name="sandbox config", is_json=True
    )
    if data is None:
        raise SandboxConfigError(
            f"Could not load sandbox config from '{path}': "
            "Invalid JSON syntax or unreadable file."
        )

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
