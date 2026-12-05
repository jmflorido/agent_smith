import pytest

from src.agent_smith.models.sandbox_config import SandboxConfig
from src.agent_smith.sandbox.worker import ExecutionResult, SandboxWorker


class TestSandboxWorkerPersistentNamespace:
    """Tests for M2-02: child process worker with persistent namespace."""

    def test_persistent_variable_across_steps(self) -> None:
        """Acceptance criterion: `x = 1` in step 1 and `print(x)` in step 2."""
        with SandboxWorker() as worker:
            res1 = worker.execute("x = 1")
            assert res1.success is True
            assert res1.stdout == ""
            assert res1.error is None

            res2 = worker.execute("print(x)")
            assert res2.success is True
            assert res2.stdout.strip() == "1"
            assert res2.error is None

    def test_persistent_functions_and_mutations_across_steps(self) -> None:
        """Functions, imports, and mutable data structures persist."""
        with SandboxWorker() as worker:
            res1 = worker.execute(
                "import math\n"
                "items = [1, 2]\n"
                "def add_item(val):\n"
                "    items.append(val)\n"
                "    return len(items)\n"
            )
            assert res1.success is True

            res2 = worker.execute(
                "count = add_item(int(math.sqrt(9)))\n"
                "print(items, count)"
            )
            assert res2.success is True
            assert res2.stdout.strip() == "[1, 2, 3] 3"

    def test_stdout_stderr_and_traceback_capture(self) -> None:
        """Verify stdout, stderr, and formatted traceback capture."""
        config = SandboxConfig(authorized_imports=["sys"])
        with SandboxWorker(config=config) as worker:
            res_io = worker.execute(
                "import sys\n"
                "print('hello stdout')\n"
                "print('hello stderr', file=sys.stderr)\n"
            )
            assert res_io.success is True
            assert res_io.stdout == "hello stdout\n"
            assert res_io.stderr == "hello stderr\n"
            assert res_io.traceback is None

            res_err = worker.execute("print('before error')\n1 / 0")
            assert res_err.success is False
            assert res_err.stdout == "before error\n"
            assert res_err.error == "ZeroDivisionError: division by zero"
            assert res_err.traceback is not None
            assert "ZeroDivisionError: division by zero" in res_err.traceback
            assert "ZeroDivisionError" in res_err.combined_output

            # Namespace still survives after an exception in a step
            worker.execute("recovered = 42")
            res_after = worker.execute("print(recovered)")
            assert res_after.stdout.strip() == "42"

    def test_tool_call_protocol_over_pipe(self) -> None:
        """Child worker invokes registered tools in the parent via pipe."""
        call_log: list[tuple[str, int, int]] = []

        def read_file_mock(
            filepath: str, start_line: int = 1, end_line: int = 10
        ) -> str:
            call_log.append((filepath, start_line, end_line))
            return f"{start_line}: def solve():\n{end_line}:     return 42"

        tools = {"read_file": read_file_mock}

        with SandboxWorker(tools=tools) as worker:
            res1 = worker.execute(
                "content = read_file("
                "'/testbed/app.py', start_line=1, end_line=2)\n"
                "print(content)"
            )
            assert res1.success is True
            assert "1: def solve():" in res1.stdout
            assert call_log == [("/testbed/app.py", 1, 2)]

            # Result stored in variable `content` persists for the next step
            res2 = worker.execute("print('solve' in content)")
            assert res2.success is True
            assert res2.stdout.strip() == "True"

    def test_tool_call_exception_reported_cleanly_to_child(self) -> None:
        """If a tool raises an error in the parent, the child receives it."""

        def failing_tool() -> None:
            raise ValueError("invalid tool argument")

        with SandboxWorker(tools={"failing_tool": failing_tool}) as worker:
            res = worker.execute("failing_tool()")
            assert res.success is False
            assert res.error is not None
            assert "ValueError: invalid tool argument" in res.error
            assert res.traceback is not None

    def test_register_tools_dynamically(self) -> None:
        """Tools can be updated dynamically on a running worker."""
        with SandboxWorker() as worker:
            worker.register_tools({"ping": lambda x: f"pong:{x}"})
            res = worker.execute("print(ping('agent'))")
            assert res.success is True
            assert res.stdout.strip() == "pong:agent"

    def test_final_answer_protocol_and_capture(self) -> None:
        """`final_answer()` is injected, captures arg, and signals end."""
        with SandboxWorker() as worker:
            res = worker.execute(
                "print('computing answer...')\n"
                "final_answer('def add(a, b): return a + b')\n"
                "print('this line must not execute')\n"
            )
            assert res.success is True
            assert res.final_answer_called is True
            assert res.final_answer_value == "def add(a, b): return a + b"
            assert res.stdout == "computing answer...\n"

    def test_final_answer_not_swallowed_by_except_exception(self) -> None:
        """`final_answer()` uses BaseException so `except Exception:` skips."""
        with SandboxWorker() as worker:
            res = worker.execute(
                "try:\n"
                "    final_answer('patch_content')\n"
                "except Exception:\n"
                "    print('swallowed')\n"
            )
            assert res.final_answer_called is True
            assert res.final_answer_value == "patch_content"
            assert "swallowed" not in res.stdout

    def test_reset_namespace_clears_variables_but_keeps_final_answer(
        self,
    ) -> None:
        """Resetting namespace clears user state while keeping tools."""
        with SandboxWorker(
            config=SandboxConfig(),
            tools={"helper": lambda: "ok"},
        ) as worker:
            worker.execute("temp_var = 99")
            worker.reset_namespace()

            res_missing = worker.execute("print(temp_var)")
            assert res_missing.success is False
            assert res_missing.error is not None
            assert "NameError" in res_missing.error

            res_tool = worker.execute("print(helper())\nfinal_answer('done')")
            assert res_tool.success is True
            assert res_tool.stdout.strip() == "ok"
            assert res_tool.final_answer_called is True
            assert res_tool.final_answer_value == "done"

    def test_control_exceptions_propagate_to_parent(self) -> None:
        """KeyboardInterrupt and SystemExit propagate out of `execute()`."""
        with SandboxWorker() as worker:
            with pytest.raises(KeyboardInterrupt):
                worker.execute("raise KeyboardInterrupt()")

            with pytest.raises(SystemExit) as exc_info:
                worker.execute("raise SystemExit(3)")
            assert exc_info.value.code == 3

    def test_execution_result_combined_output_helper(self) -> None:
        """ExecutionResult.combined_output joins stdout, stderr, and error."""
        result = ExecutionResult(
            stdout="out",
            stderr="err",
            error="ValueError: bad",
            traceback=None,
        )
        assert result.combined_output == "out\nerr\nValueError: bad"
