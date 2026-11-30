import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pytest
from pydantic import ValidationError

from src.agent_smith.models import (
    MBPPTaskInput,
    SandboxConfig,
    SolutionOutput,
    StepMetrics,
    SWEBenchTaskInput,
)

MOULINETTE_MBPP_DATA = (
    Path(__file__).resolve().parent.parent
    / "moulinette"
    / "moulinette"
    / "mbpp"
    / "data"
    / "sanitized_tasks.json"
)


class TestMoulinetteJsonLoading:
    """Validate JSON payloads dumped by moulinette load without errors."""

    def test_moulinette_mbpp_dump_json_loads_without_errors(self) -> None:
        """Exact JSON structure from `moulinette_eval dump mbpp`."""
        moulinette_mbpp_dump_json = json.dumps(
            {
                "task_id": 2,
                "task_definition": (
                    "Write a function to find the similar elements "
                    "from the given two tuple lists."
                ),
                "function_definition": (
                    "def similar_elements(test_tup1, test_tup2):"
                ),
                "test_imports": [],
                "test_list": [
                    (
                        "assert set(similar_elements((1, 2, 3, 4),"
                        "(5, 4, 3, 7))) == set((3, 4))"
                    ),
                    (
                        "assert set(similar_elements((11, 12, 14, 13),"
                        "(17, 15, 14, 13))) == set((13, 14))"
                    ),
                ],
            },
            indent=2,
        )
        task = MBPPTaskInput.model_validate_json(moulinette_mbpp_dump_json)
        assert task.task_id == 2
        assert task.function_definition == (
            "def similar_elements(test_tup1, test_tup2):"
        )
        assert task.test_imports == []
        assert len(task.test_list) == 2

    @pytest.mark.skipif(
        not MOULINETTE_MBPP_DATA.exists(),
        reason="moulinette sanitized_tasks.json not present locally",
    )
    def test_all_moulinette_sanitized_mbpp_tasks_load_without_errors(
        self,
    ) -> None:
        """Simulate `dump mbpp` across all sanitized_tasks.json entries."""
        raw_tasks: List[Dict[str, Any]] = json.loads(
            MOULINETTE_MBPP_DATA.read_text(encoding="utf-8")
        )
        assert len(raw_tasks) > 0

        for raw in raw_tasks:
            test_imports = raw.get("test_imports", [])
            test_list = raw.get("test_list", [])
            dumped_payload = {
                "task_id": raw["task_id"],
                "task_definition": raw["task_definition"],
                "function_definition": raw["function_definition"],
                "test_imports": (
                    test_imports[1:] if len(test_imports) > 1 else []
                ),
                "test_list": test_list[1:] if len(test_list) > 1 else [],
            }
            json_str = json.dumps(dumped_payload, indent=2)
            loaded = MBPPTaskInput.model_validate_json(json_str)
            assert loaded.task_id == raw["task_id"]
            assert loaded.function_definition.startswith("def ")

    def test_moulinette_swebench_dump_json_loads_without_errors(self) -> None:
        """Exact JSON structure from `moulinette_eval dump swebench`."""
        img = "swebench/sweb.eval.x86_64.sympy_1776_sympy-23534:latest"
        moulinette_swebench_dump_json = json.dumps(
            {
                "instance_id": "sympy__sympy-23534",
                "problem_statement": (
                    "Using symbols() with cls=Function and Tuple "
                    "fails to apply cls to elements."
                ),
                "docker_image": img,
                "eval_script": (
                    "#!/bin/bash\nset -uxo pipefail\n"
                    "pytest sympy/core/tests/test_symbol.py"
                ),
                "hints_text": (
                    "Check how symbols iterates over names "
                    "when creating instances."
                ),
                "repo": "sympy/sympy",
            },
            indent=2,
        )
        task = SWEBenchTaskInput.model_validate_json(
            moulinette_swebench_dump_json
        )
        assert task.instance_id == "sympy__sympy-23534"
        assert task.docker_image == img
        assert task.repo == "sympy/sympy"
        assert "pytest" in task.eval_script

    def test_moulinette_swebench_exam_pool_dumps_load_without_errors(
        self,
    ) -> None:
        """Verify all exam pool SWE-bench instance dumps load cleanly."""
        exam_pool_ids = [
            "django__django-11066",
            "pydata__xarray-4629",
            "scikit-learn__scikit-learn-13439",
            "sympy__sympy-13480",
            "sympy__sympy-18189",
            "sympy__sympy-14711",
        ]
        for instance_id in exam_pool_ids:
            repo = instance_id.split("-")[0].replace("__", "/")
            image_key = instance_id.lower().replace("__", "_1776_")
            docker_img = f"swebench/sweb.eval.x86_64.{image_key}:latest"
            dumped_json = json.dumps(
                {
                    "instance_id": instance_id,
                    "problem_statement": f"Fix issue in {instance_id}",
                    "docker_image": docker_img,
                    "eval_script": "#!/bin/bash\npytest",
                    "hints_text": "",
                    "repo": repo,
                }
            )
            task = SWEBenchTaskInput.model_validate_json(dumped_json)
            assert task.instance_id == instance_id
            assert task.repo == repo


class TestSolutionOutputFullSerialization:
    """Validate SolutionOutput serializes with all fields for moulinette."""

    EXPECTED_SOLUTION_FIELDS = {
        "task_id",
        "benchmark",
        "success",
        "solution",
        "iterations",
        "total_requests",
        "total_input_tokens",
        "total_output_tokens",
        "total_time_seconds",
        "steps",
        "system_prompt",
        "error",
        "timestamp",
    }

    EXPECTED_STEP_FIELDS = {
        "step",
        "input_tokens",
        "output_tokens",
        "request_time_ms",
        "timestamp",
        "api_url",
        "model_name",
        "llm_output",
        "sandbox_input",
        "sandbox_output",
        "retries",
    }

    def test_solution_output_serializes_all_fields(self) -> None:
        """Ensure model_dump() and model_dump_json() include every field."""
        code_str = (
            "def similar_elements(a, b):\n" "    return tuple(set(a) & set(b))"
        )
        step = StepMetrics(
            step=1,
            input_tokens=250,
            output_tokens=90,
            request_time_ms=340.2,
            api_url="https://openrouter.ai/api/v1",
            model_name="qwen/qwen3-235b-a22b-2507",
            llm_output=code_str,
            sandbox_input="assert similar_elements((1, 2), (2, 3)) == (2,)",
            sandbox_output="OK",
            retries=0,
        )
        solution = SolutionOutput(
            task_id="2",
            benchmark="mbpp",
            success=True,
            solution=code_str,
            iterations=1,
            total_requests=1,
            total_input_tokens=250,
            total_output_tokens=90,
            total_time_seconds=0.85,
            steps=[step],
            system_prompt="You are a Python coding assistant.",
            error=None,
        )

        # Check dict dump has all expected keys
        dumped_dict = solution.model_dump()
        assert set(dumped_dict.keys()) == self.EXPECTED_SOLUTION_FIELDS
        assert set(dumped_dict["steps"][0].keys()) == self.EXPECTED_STEP_FIELDS

        # Check JSON string dump has all expected keys when parsed
        json_str = solution.model_dump_json(indent=2)
        parsed_json = json.loads(json_str)
        assert set(parsed_json.keys()) == self.EXPECTED_SOLUTION_FIELDS
        assert set(parsed_json["steps"][0].keys()) == self.EXPECTED_STEP_FIELDS

        # Verify values and types in serialized JSON
        assert parsed_json["task_id"] == "2"
        assert parsed_json["benchmark"] == "mbpp"
        assert parsed_json["success"] is True
        assert parsed_json["iterations"] == 1
        assert parsed_json["total_requests"] == 1
        assert parsed_json["total_input_tokens"] == 250
        assert parsed_json["total_output_tokens"] == 90
        assert parsed_json["total_time_seconds"] == 0.85
        assert (
            parsed_json["system_prompt"]
            == "You are a Python coding assistant."
        )
        assert parsed_json["error"] is None
        datetime.fromisoformat(parsed_json["timestamp"])
        datetime.fromisoformat(parsed_json["steps"][0]["timestamp"])

    def test_solution_output_with_defaults_still_serializes_all_fields(
        self,
    ) -> None:
        """Even with defaults, all 13 fields must appear in serialized JSON."""
        solution = SolutionOutput(
            task_id="42",
            benchmark="mbpp",
            success=False,
            solution="",
            iterations=0,
            total_requests=0,
            total_input_tokens=0,
            total_output_tokens=0,
            total_time_seconds=0.0,
        )
        parsed = json.loads(solution.model_dump_json())
        assert set(parsed.keys()) == self.EXPECTED_SOLUTION_FIELDS
        assert parsed["steps"] == []
        assert parsed["system_prompt"] == ""
        assert parsed["error"] is None
        assert isinstance(parsed["timestamp"], str)

    def test_solution_output_file_dump_and_load(self, tmp_path: Path) -> None:
        """Simulates writing solution.json to disk and validating it back."""
        step1 = StepMetrics(
            step=1,
            input_tokens=300,
            output_tokens=120,
            request_time_ms=512.3,
        )
        patch_str = (
            "diff --git a/sympy/core/symbol.py b/sympy/core/symbol.py\n"
        )
        solution = SolutionOutput(
            task_id="sympy__sympy-23534",
            benchmark="swebench",
            success=True,
            solution=patch_str,
            iterations=1,
            total_requests=1,
            total_input_tokens=300,
            total_output_tokens=120,
            total_time_seconds=5.4,
            steps=[step1],
            system_prompt="Fix the bug.",
            error=None,
        )

        solution_file = tmp_path / "solution.json"
        solution_file.write_text(
            solution.model_dump_json(indent=2), encoding="utf-8"
        )

        loaded_dict = json.loads(solution_file.read_text(encoding="utf-8"))
        assert set(loaded_dict.keys()) == self.EXPECTED_SOLUTION_FIELDS
        assert set(loaded_dict["steps"][0].keys()) == self.EXPECTED_STEP_FIELDS

        reloaded = SolutionOutput.model_validate(loaded_dict)
        assert reloaded == solution

    def test_solution_output_invalid_nested_step_json_raises_error(
        self,
    ) -> None:
        bad_payload = {
            "task_id": "1",
            "benchmark": "mbpp",
            "success": True,
            "solution": "def f(): pass",
            "iterations": 1,
            "total_requests": 1,
            "total_input_tokens": 10,
            "total_output_tokens": 10,
            "total_time_seconds": 0.5,
            "steps": [{"step": "not-an-int"}],
        }
        with pytest.raises(ValidationError):
            SolutionOutput.model_validate_json(json.dumps(bad_payload))


class TestSandboxConfigJsonDump:
    """Tests validating JSON serialization and loading for SandboxConfig."""

    def test_default_sandbox_config_dump_and_reload(self) -> None:
        config = SandboxConfig()
        json_str = config.model_dump_json()
        parsed = json.loads(json_str)

        assert set(parsed.keys()) == {
            "authorized_imports",
            "allowed_directories",
            "max_execution_time_seconds",
            "max_memory_mb",
        }
        assert "math" in parsed["authorized_imports"]
        assert parsed["allowed_directories"] == ["/testbed", "/tmp/agent"]
        assert parsed["max_execution_time_seconds"] == 30
        assert parsed["max_memory_mb"] == 512

        reloaded = SandboxConfig.model_validate_json(json_str)
        assert reloaded == config
