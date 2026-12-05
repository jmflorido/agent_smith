import os
import signal
import threading
import time

import pytest

from src.agent_smith.sandbox.worker import SandboxWorker


class TestSandboxControlExceptionPropagation:
    """Tests for M2-10: `KeyboardInterrupt` and `SystemExit` propagation."""

    def test_keyboard_interrupt_propagates_with_args(self) -> None:
        """`KeyboardInterrupt` raised in sandbox code reaches the caller."""
        with SandboxWorker() as worker:
            with pytest.raises(KeyboardInterrupt) as exc_info:
                worker.execute("raise KeyboardInterrupt('user stopped')")
            assert exc_info.value.args == ("user stopped",)
            # Child process is cleanly stopped on control exception
            assert worker.is_alive is False

    @pytest.mark.parametrize(
        "code_expr,expected_code",
        [
            ("raise SystemExit()", None),
            ("raise SystemExit(0)", 0),
            ("raise SystemExit(1)", 1),
            ("raise SystemExit(42)", 42),
            ("raise SystemExit('fatal shutdown')", "fatal shutdown"),
        ],
    )
    def test_system_exit_propagates_with_exact_code(
        self,
        code_expr: str,
        expected_code: object,
    ) -> None:
        """`SystemExit` raised in sandbox code reaches the caller intact."""
        with SandboxWorker() as worker:
            with pytest.raises(SystemExit) as exc_info:
                worker.execute(code_expr)
            assert exc_info.value.code == expected_code
            assert worker.is_alive is False

    def test_not_swallowed_by_except_exception_in_sandbox_code(self) -> None:
        """`except Exception:` inside sandbox code cannot silence them."""
        with SandboxWorker() as worker:
            with pytest.raises(KeyboardInterrupt):
                worker.execute(
                    "try:\n"
                    "    raise KeyboardInterrupt()\n"
                    "except Exception:\n"
                    "    print('must not catch')\n"
                )

            with pytest.raises(SystemExit) as exc_info:
                worker.execute(
                    "try:\n"
                    "    raise SystemExit(7)\n"
                    "except Exception:\n"
                    "    print('must not catch')\n"
                )
            assert exc_info.value.code == 7

    def test_control_exceptions_from_mcp_tools_propagate(self) -> None:
        """`KeyboardInterrupt` and `SystemExit` inside MCP tools propagate."""

        def interrupt_tool() -> str:
            raise KeyboardInterrupt("tool interrupted")

        def exit_tool() -> str:
            raise SystemExit(9)

        with SandboxWorker(
            tools={
                "interrupt_tool": interrupt_tool,
                "exit_tool": exit_tool,
            }
        ) as worker:
            with pytest.raises(KeyboardInterrupt) as ki_info:
                worker.execute("interrupt_tool()")
            assert ki_info.value.args == ("tool interrupted",)

            with pytest.raises(SystemExit) as se_info:
                worker.execute("exit_tool()")
            assert se_info.value.code == 9

    def test_os_sigint_to_child_propagates_keyboard_interrupt(self) -> None:
        """A real OS `SIGINT` delivered to the child reaches the parent."""
        with SandboxWorker() as worker:
            worker.start()
            assert worker._process is not None
            child_pid = worker._process.pid
            assert child_pid is not None

            def _send_sigint() -> None:
                time.sleep(0.15)
                os.kill(child_pid, signal.SIGINT)

            sender = threading.Thread(target=_send_sigint, daemon=True)
            sender.start()
            try:
                with pytest.raises(KeyboardInterrupt):
                    worker.execute("while True:\n    pass\n")
            finally:
                sender.join(timeout=1.0)
