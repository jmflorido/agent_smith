import json
from datetime import datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.agent_smith.models.sandbox_config import SandboxConfig
from src.agent_smith.models.solution_output import SolutionOutput
from src.agent_smith.models.step_metrics import StepMetrics
from src.agent_smith.models.swe_bench_task_input import SWEBenchTaskInput


class TestSandboxConfigJsonDump:
    """Tests validating real JSON dumps for SandboxConfig."""

    def test_default_sandbox_config_dump_and_reload(self) -> None:
        config = SandboxConfig()
        json_str = config.model_dump_json()

        # Verify it is valid standard JSON
        parsed = json.loads(json_str)
        assert isinstance(parsed, dict)
        assert "math" in parsed["authorized_imports"]
        assert parsed["allowed_directories"] == ["/testbed", "/tmp/agent"]
        assert parsed["max_execution_time_seconds"] == 30
        assert parsed["max_memory_mb"] == 512

        # Round-trip validation via model_validate_json and model_validate
        reloaded_from_json = SandboxConfig.model_validate_json(json_str)
        reloaded_from_dict = SandboxConfig.model_validate(parsed)
        assert reloaded_from_json == config
        assert reloaded_from_dict == config

    def test_custom_sandbox_config_json_dump(self) -> None:
        custom = SandboxConfig(
            authorized_imports=["json", "re"],
            allowed_directories=["/tmp/custom"],
            max_execution_time_seconds=60,
            max_memory_mb=1024,
        )
        dumped_dict = custom.model_dump()
        json_str = json.dumps(dumped_dict)

        reloaded = SandboxConfig.model_validate_json(json_str)
        assert reloaded.authorized_imports == ["json", "re"]
        assert reloaded.allowed_directories == ["/tmp/custom"]
        assert reloaded.max_execution_time_seconds == 60
        assert reloaded.max_memory_mb == 1024

    def test_invalid_sandbox_config_json_raises_error(self) -> None:
        invalid_json = json.dumps(
            {
                "authorized_imports": "not-a-list",
                "max_execution_time_seconds": "invalid-int",
            }
        )
        with pytest.raises(ValidationError):
            SandboxConfig.model_validate_json(invalid_json)


class TestStepMetricsJsonDump:
    """Tests validating real JSON dumps for StepMetrics."""

    def test_step_metrics_full_json_roundtrip(self) -> None:
        step = StepMetrics(
            step=1,
            input_tokens=150,
            output_tokens=85,
            request_time_ms=420.5,
            timestamp="2026-11-30T06:00:00",
            api_url="https://openrouter.ai/api/v1",
            model_name="qwen/qwen3-235b-a22b-2507",
            llm_output="```python\ndef add(a, b): return a + b\n```",
            sandbox_input="def add(a, b): return a + b\nassert add(1, 2) == 3",
            sandbox_output="OK",
            retries=1,
        )
        json_str = step.model_dump_json()
        raw_data = json.loads(json_str)

        assert raw_data["step"] == 1
        assert raw_data["input_tokens"] == 150
        assert raw_data["output_tokens"] == 85
        assert raw_data["request_time_ms"] == 420.5
        assert raw_data["retries"] == 1

        reloaded = StepMetrics.model_validate_json(json_str)
        assert reloaded == step

    def test_step_metrics_minimal_defaults_json_dump(self) -> None:
        step = StepMetrics(
            step=2,
            input_tokens=200,
            output_tokens=100,
            request_time_ms=310.0,
        )
        json_str = json.dumps(step.model_dump())
        reloaded = StepMetrics.model_validate_json(json_str)

        assert reloaded.step == 2
        assert reloaded.api_url == ""
        assert reloaded.model_name == ""
        assert reloaded.llm_output == ""
        assert reloaded.sandbox_input == ""
        assert reloaded.sandbox_output == ""
        assert reloaded.retries == 0
        # Verify timestamp is a valid ISO 8601 string
        datetime.fromisoformat(reloaded.timestamp)

    def test_step_metrics_missing_required_fields_in_json(self) -> None:
        incomplete_json = json.dumps({"step": 1, "input_tokens": 100})
        with pytest.raises(ValidationError):
            StepMetrics.model_validate_json(incomplete_json)


class TestSWEBenchTaskInputJsonDump:
    """Tests validating real JSON dumps for SWEBenchTaskInput."""

    def test_swebench_task_input_json_roundtrip(self) -> None:
        task = SWEBenchTaskInput(
            instance_id="sympy__sympy-23534",
            problem_statement="Fix issue with symbols in SymPy.",
            docker_image="swebench/sweb.eval.x86_64.sympy_1776_sympy-23534:latest",
            eval_script="#!/bin/bash\npytest",
            hints_text="Check sympy/core/symbol.py",
            repo="sympy/sympy",
        )
        json_str = task.model_dump_json()
        parsed = json.loads(json_str)

        assert parsed["instance_id"] == "sympy__sympy-23534"
        assert parsed["repo"] == "sympy/sympy"

        reloaded = SWEBenchTaskInput.model_validate_json(json_str)
        assert reloaded == task

    def test_swebench_task_input_optional_defaults_json_dump(self) -> None:
        task = SWEBenchTaskInput(
            instance_id="django__django-11099",
            problem_statement="UsernameValidator allows trailing newline.",
            docker_image="swebench/sweb.eval.x86_64.django_11099:latest",
            eval_script="#!/bin/bash\n./runtests.py",
        )
        dumped_str = json.dumps(task.model_dump())
        reloaded = SWEBenchTaskInput.model_validate_json(dumped_str)

        assert reloaded.hints_text == ""
        assert reloaded.repo == ""
        assert reloaded == task


class TestSolutionOutputJsonDump:
    """Tests validating real JSON dumps (solution.json format) for SolutionOutput."""

    def test_solution_output_with_nested_steps_json_dump(self) -> None:
        step1 = StepMetrics(
            step=1,
            input_tokens=300,
            output_tokens=120,
            request_time_ms=512.3,
            api_url="https://openrouter.ai/api/v1",
            model_name="qwen/qwen3-235b-a22b-2507",
            llm_output="def solve(): pass",
            sandbox_input="solve()",
            sandbox_output="AssertionError",
            retries=0,
        )
        step2 = StepMetrics(
            step=2,
            input_tokens=450,
            output_tokens=130,
            request_time_ms=610.7,
            api_url="https://openrouter.ai/api/v1",
            model_name="qwen/qwen3-235b-a22b-2507",
            llm_output="def solve(): return 42",
            sandbox_input="assert solve() == 42",
            sandbox_output="PASSED",
            retries=0,
        )

        solution = SolutionOutput(
            task_id="mbpp_101",
            benchmark="mbpp",
            success=True,
            solution="def solve():\n    return 42\n",
            iterations=2,
            total_requests=2,
            total_input_tokens=750,
            total_output_tokens=250,
            total_time_seconds=1.25,
            steps=[step1, step2],
            system_prompt="You are an expert Python programmer.",
            error=None,
        )

        # Dump using model_dump_json and standard json.dumps(model_dump())
        pydantic_json = solution.model_dump_json(indent=2)
        stdlib_json = json.dumps(solution.model_dump(), indent=2)

        parsed_pydantic = json.loads(pydantic_json)
        parsed_stdlib = json.loads(stdlib_json)
        assert parsed_pydantic == parsed_stdlib

        # Verify nested structure in raw JSON dict
        assert parsed_pydantic["task_id"] == "mbpp_101"
        assert parsed_pydantic["success"] is True
        assert parsed_pydantic["error"] is None
        assert len(parsed_pydantic["steps"]) == 2
        assert parsed_pydantic["steps"][0]["step"] == 1
        assert parsed_pydantic["steps"][1]["sandbox_output"] == "PASSED"

        # Validate reloading from JSON string
        reloaded = SolutionOutput.model_validate_json(pydantic_json)
        assert reloaded == solution
        assert len(reloaded.steps) == 2
        assert isinstance(reloaded.steps[0], StepMetrics)

    def test_solution_output_file_dump_and_load(
        self, tmp_path: Path
    ) -> None:
        """Simulates writing solution.json to disk and validating it back."""
        solution = SolutionOutput(
            task_id="sympy__sympy-23534",
            benchmark="swebench",
            success=False,
            solution="",
            iterations=1,
            total_requests=3,
            total_input_tokens=500,
            total_output_tokens=0,
            total_time_seconds=5.4,
            steps=[],
            system_prompt="Fix the bug.",
            error="Timeout exceeded while waiting for LLM response",
        )

        solution_file = tmp_path / "solution.json"
        with open(solution_file, "w", encoding="utf-8") as f:
            json.dump(solution.model_dump(), f, indent=2)

        with open(solution_file, "r", encoding="utf-8") as f:
            loaded_dict = json.load(f)

        reloaded = SolutionOutput.model_validate(loaded_dict)
        assert reloaded == solution
        assert reloaded.success is False
        assert reloaded.error == "Timeout exceeded while waiting for LLM response"

    def test_solution_output_invalid_nested_step_json_raises_error(self) -> None:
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
