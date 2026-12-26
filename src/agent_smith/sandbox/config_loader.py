from pathlib import Path
from typing import Union

from agent_smith.models.sandbox_config import SandboxConfig
from utils.constants import Constants
from utils.files_utils import FilesUtils, FileUtilsError


class SandboxConfigError(FileUtilsError):
    """Raised when the sandbox configuration file is missing or invalid."""


def load_sandbox_config(
    config_path: Union[str, Path, None] = None,
) -> SandboxConfig:
    """Load and validate a SandboxConfig from a JSON file path.

    If `config_path` is None, returns a `SandboxConfig` with default values.
    Delegates path resolution, file validation, JSON parsing, and Pydantic
    validation to `FilesUtils.load_model`.
    """
    if config_path is None:
        return SandboxConfig()

    files = FilesUtils()
    try:
        config = files.load_model(
            config_path,
            SandboxConfig,
            alt_name="sandbox config",
            fallback_dir=Constants.SANDBOX_CONFIG_FALLBACK_DIR,
            raise_on_error=True,
        )
    except FileUtilsError as exc:
        raise SandboxConfigError(str(exc)) from exc

    if config is None:
        raise SandboxConfigError(
            f"Could not load sandbox config from '{config_path}'"
        )
    return config
