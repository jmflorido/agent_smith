import json
from pathlib import Path

from agent_smith.models import (
    MBPPTaskInput,
    SandboxConfig,
    SolutionOutput,
    SWEBenchTaskInput,
)
from utils.files_utils import FilesUtils


class TestFilesUtils:
    """Tests for FilesUtils reading, Pydantic loading, and writing."""

    def test_load_model_sandbox_config(self) -> None:
        utils = FilesUtils()
        config = utils.load_model(
            "configs/sandbox_template.json",
            SandboxConfig,
            alt_name="sandbox config",
        )
        assert config is not None
        assert isinstance(config, SandboxConfig)
        assert config.max_execution_time_seconds == 30
        assert config.max_memory_mb == 512

    def test_load_model_mbpp_and_swebench_tasks(self, tmp_path: Path) -> None:
        utils = FilesUtils()

        mbpp_file = tmp_path / "mbpp_task.json"
        mbpp_file.write_text(
            json.dumps(
                {
                    "task_id": 2,
                    "task_definition": "Find similar elements.",
                    "function_definition": "def similar_elements(a, b):",
                    "test_imports": [],
                    "test_list": [
                        "assert similar_elements((1,), (1,)) == (1,)"
                    ],
                }
            ),
            encoding="utf-8",
        )
        mbpp = utils.load_model(mbpp_file, MBPPTaskInput)
        assert mbpp is not None
        assert mbpp.task_id == 2

        swe_file = tmp_path / "swebench_task.json"
        swe_file.write_text(
            json.dumps(
                {
                    "instance_id": "sympy__sympy-14711",
                    "problem_statement": "vector add 0 error",
                    "docker_image": "swebench/test:latest",
                    "eval_script": "#!/bin/bash\npytest",
                    "hints_text": "",
                    "repo": "sympy/sympy",
                }
            ),
            encoding="utf-8",
        )
        swe = utils.load_model(swe_file, SWEBenchTaskInput)
        assert swe is not None
        assert swe.instance_id == "sympy__sympy-14711"

    def test_load_model_returns_none_on_validation_error(
        self, tmp_path: Path
    ) -> None:
        utils = FilesUtils()
        bad_file = tmp_path / "bad_config.json"
        bad_file.write_text(
            json.dumps({"max_execution_time_seconds": -10}),
            encoding="utf-8",
        )
        result = utils.load_model(bad_file, SandboxConfig)
        assert result is None

    def test_write_and_load_solution_output_roundtrip(
        self, tmp_path: Path
    ) -> None:
        utils = FilesUtils()
        solution = SolutionOutput(
            task_id="390",
            benchmark="mbpp",
            success=True,
            solution="def add_string(l, s): return [s.format(i) for i in l]",
            iterations=1,
            total_requests=1,
            total_input_tokens=200,
            total_output_tokens=50,
            total_time_seconds=0.8,
        )
        out_file = tmp_path / "solution.json"
        utils.write_results(solution, out_file)

        loaded = utils.load_model(out_file, SolutionOutput)
        assert loaded == solution

    def test_disallowed_extensions_rejected(self, tmp_path: Path) -> None:
        utils = FilesUtils()
        for ext in (".pkl", ".pickle", ".npy"):
            out_path = tmp_path / f"artifact{ext}"
            assert utils.get_secure_output_path(out_path) is None
            utils.write_results({"a": 1}, out_path)
            assert not out_path.exists()

    def test_open_and_write_text_files(self, tmp_path: Path) -> None:
        utils = FilesUtils()
        md_file = tmp_path / "report.md"
        utils.write_results("# Benchmark Report\n", md_file)
        content = utils.open_files(md_file)
        assert content == "# Benchmark Report\n"
