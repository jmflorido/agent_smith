import json
import logging
from pathlib import Path

import pytest

from src.agent_smith.models.sandbox_config import SandboxConfig
from src.agent_smith.sandbox.__main__ import run_sandbox_cli
from src.agent_smith.sandbox.config_loader import (
    SandboxConfigError,
    load_sandbox_config,
)


class TestSandboxConfigLoader:
    """Tests for sandbox_template.json and Pydantic config validation."""

    def test_root_sandbox_template_json_matches_defaults(self) -> None:
        template_path = Path("sandbox_template.json")
        assert template_path.exists()

        config = load_sandbox_config(template_path)
        assert config == SandboxConfig()

    def test_configs_sandbox_template_json_matches_defaults(self) -> None:
        template_path = Path("configs/sandbox_template.json")
        assert template_path.exists()

        config = load_sandbox_config(template_path)
        assert config == SandboxConfig()

    def test_run_sandbox_cli_with_template(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO):
            exit_code = run_sandbox_cli(["sandbox_template.json"])
        assert exit_code == 0

        assert "Sandbox configuration applied (sandbox_template.json)" in (
            caplog.text
        )
        assert "Max execution time: 30s" in caplog.text
        assert "Max memory: 512 MB" in caplog.text

    def test_missing_file_raises_clear_error(self) -> None:
        with pytest.raises(SandboxConfigError) as exc_info:
            load_sandbox_config("non_existent_sandbox.json")
        assert "Sandbox config file not found" in str(exc_info.value)

    def test_malformed_json_raises_clear_error(self, tmp_path: Path) -> None:
        bad_file = tmp_path / "broken.json"
        bad_file.write_text("{ invalid json ", encoding="utf-8")

        with pytest.raises(SandboxConfigError) as exc_info:
            load_sandbox_config(bad_file)
        assert "Invalid JSON syntax" in str(exc_info.value)

    def test_invalid_field_types_raise_clear_pydantic_message(
        self, tmp_path: Path
    ) -> None:
        bad_config = tmp_path / "bad_types.json"
        bad_config.write_text(
            json.dumps(
                {
                    "authorized_imports": "math",
                    "max_execution_time_seconds": -5,
                    "unknown_field": True,
                }
            ),
            encoding="utf-8",
        )

        with pytest.raises(SandboxConfigError) as exc_info:
            load_sandbox_config(bad_config)

        msg = str(exc_info.value)
        assert "Invalid sandbox configuration" in msg
        assert "authorized_imports" in msg
        assert "max_execution_time_seconds" in msg
        assert "unknown_field" in msg