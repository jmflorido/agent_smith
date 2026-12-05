import time

from src.agent_smith.models.sandbox_config import SandboxConfig
from src.agent_smith.sandbox.worker import SandboxWorker


class TestSandboxExecutionTimeout:
    """Tests for M2-07: timeout, partial output, and MCP exemption."""

    def test_acceptance_criteria_while_true_killed_and_relaunched(
        self,
    ) -> None:
        """Acceptance criteria:
        `while True: pass` is cut at the configured time with an explicit
        warning, partial output is preserved, and the worker is relaunched.
        """
        config = SandboxConfig(max_execution_time_seconds=1)
        with SandboxWorker(config=config) as worker:
            # 1. Define a variable before the infinite loop
            res_init = worker.execute("persisted_var = 123")
            assert res_init.success is True

            # 2. Run code that prints partial output and hangs in a loop
            start = time.monotonic()
            res_timeout = worker.execute(
                "print('partial line before hang')\n"
                "while True:\n"
                "    pass\n"
            )
            elapsed = time.monotonic() - start

            assert res_timeout.success is False
            assert res_timeout.timed_out is True
            assert elapsed < 3.0
            assert "partial line before hang" in res_timeout.stdout
            assert res_timeout.error is not None
            assert "TimeoutError" in res_timeout.error
            assert "1s" in res_timeout.error
            assert "partial" in res_timeout.error
            assert "state were lost" in res_timeout.error

            # 3. Verify the child worker was relaunched and is usable, and that
            # previous in-memory state was indeed reset as warned
            assert worker.is_alive is True
            res_lost = worker.execute("print(persisted_var)")
            assert res_lost.success is False
            assert res_lost.error is not None
            assert "NameError" in res_lost.error

            res_fresh = worker.execute("x = 7\nprint(x * 6)")
            assert res_fresh.success is True
            assert res_fresh.stdout.strip() == "42"

    def test_timeout_does_not_apply_to_mcp_tool_execution(self) -> None:
        """Time spent inside parent-side MCP tool execution is excluded from
        the sandbox timeout (§V.2: 'Actions performed by the MCP server are not
        subject to the sandbox timeout').
        """

        def slow_mcp_tool(label: str) -> str:
            # Sleep longer than the sandbox code execution timeout
            time.sleep(0.45)
            return f"completed:{label}"

        config = SandboxConfig(max_execution_time_seconds=1)
        with SandboxWorker(
            config=config,
            tools={"slow_mcp_tool": slow_mcp_tool},
        ) as worker:
            # Override code execution timeout to 0.2s while the MCP tool takes
            # 0.45s twice (0.9s total tool time, <0.05s sandbox Python time).
            res = worker.execute(
                "a = slow_mcp_tool('first')\n"
                "b = slow_mcp_tool('second')\n"
                "print(a, b)\n",
                timeout_seconds=0.2,
            )
            assert res.timed_out is False
            assert res.success is True
            assert res.stdout.strip() == "completed:first completed:second"
