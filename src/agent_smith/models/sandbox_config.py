from typing import List

from pydantic import BaseModel, ConfigDict, Field

from utils.constants import Constants


class SandboxConfig(BaseModel):
    """Sandbox configuration for student solutions.
    Uses allowlist approach: only imports in authorized_imports are allowed.
    Everything else is blocked by default.
    """

    model_config = ConfigDict(extra="forbid")
    authorized_imports: List[str] = Field(
        default_factory=lambda: list(Constants.DEFAULT_AUTHORIZED_IMPORTS)
    )
    allowed_directories: List[str] = Field(
        default_factory=lambda: list(Constants.DEFAULT_ALLOWED_DIRECTORIES)
    )
    max_execution_time_seconds: int = Field(
        default=Constants.DEFAULT_MAX_EXECUTION_TIME_SECONDS, gt=0
    )
    max_memory_mb: int = Field(default=Constants.DEFAULT_MAX_MEMORY_MB, gt=0)
