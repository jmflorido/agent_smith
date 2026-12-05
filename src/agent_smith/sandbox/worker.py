import io
import multiprocessing
import traceback
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import Any, Callable, Dict, Optional

import encodings.idna  # noqa: F401
from src.agent_smith.models.sandbox_config import SandboxConfig
from src.agent_smith.sandbox.builtins_guard import (
    build_restricted_builtins,
    validate_builtins_and_attributes_ast,
)
from src.agent_smith.sandbox.filesystem_guard import FilesystemAuditGuard
from src.agent_smith.sandbox.imports_guard import validate_imports_ast
from src.agent_smith.sandbox.network_guard import NetworkAuditGuard


@dataclass(frozen=True)
class ExecutionResult:
    """Result of executing a code snippet inside the sandbox worker process.

    Attributes:
        stdout: Captured standard output emitted during code execution.
        stderr: Captured standard error emitted during code execution.
        error: Exception message if execution failed, or None on success.
        traceback: Formatted exception traceback if an exception occurred.
        final_answer_called: True if `final_answer(...)` was invoked.
        final_answer_value: String representation of the argument passed to
            `final_answer(...)`, or None if not called.
    """

    stdout: str = ""
    stderr: str = ""
    error: Optional[str] = None
    traceback: Optional[str] = None
    final_answer_called: bool = False
    final_answer_value: Optional[str] = None

    @property
    def success(self) -> bool:
        """Return True if the code executed without raising an exception."""
        return self.error is None

    @property
    def combined_output(self) -> str:
        """Return combined stdout, stderr, and traceback for observations."""
        parts = []
        if self.stdout:
            parts.append(self.stdout)
        if self.stderr:
            parts.append(self.stderr)
        if self.traceback:
            parts.append(self.traceback)
        elif self.error:
            parts.append(self.error)
        return "\n".join(parts)


class _FinalAnswerSignal(BaseException):
    """Internal control-flow signal raised when `final_answer()` is called.

    Inherits from `BaseException` so that standard `except Exception:` blocks
    inside user/LLM code do not accidentally swallow the termination signal.
    """

    def __init__(self, value: Any) -> None:
        super().__init__()
        self.value = "" if value is None else str(value)


def _make_tool_proxy(
    conn: Connection,
    tool_name: str,
) -> Callable[..., Any]:
    """Create a callable proxy in the child process that forwards via pipe."""

    def _tool_wrapper(*args: Any, **kwargs: Any) -> Any:
        conn.send(
            {
                "type": "tool_call",
                "name": tool_name,
                "args": args,
                "kwargs": kwargs,
            }
        )
        response = conn.recv()
        if not isinstance(response, dict):
            raise RuntimeError("Invalid tool response received from parent.")
        status = response.get("status")
        if status == "ok":
            return response.get("result")
        error_msg = response.get("error", f"Tool '{tool_name}' failed.")
        raise RuntimeError(error_msg)

    _tool_wrapper.__name__ = tool_name
    _tool_wrapper.__qualname__ = tool_name
    return _tool_wrapper


def _worker_loop(
    conn: Connection,
    config_data: Dict[str, Any],
    tool_names: list[str],
) -> None:
    """Child process loop maintaining a persistent execution namespace.

    Communicates with the parent process over `conn` using dict messages:
    - Parent -> Child:
        * `{"type": "execute", "code": "<python code>"}`
        * `{"type": "register_tools", "tool_names": [...]}`
        * `{"type": "reset"}`
        * `{"type": "shutdown"}`
    - Child -> Parent:
        * `{"type": "tool_call", "name": str, "args": tuple, "kwargs": dict}`
          (expects `{"status": "ok", "result": ...}` or
           `{"status": "error", "error": ...}` back from parent)
        * `{"type": "final_answer", "value": str, "stdout": str,
            "stderr": str}`
        * `{"type": "result", "stdout": str, "stderr": str,
            "error": Optional[str], "traceback": Optional[str]}`
        * `{"type": "control_exception", "exc_type": str, "code": Any,
            "stdout": str, "stderr": str}`
    """
    config = SandboxConfig.model_validate(config_data)
    fs_guard = FilesystemAuditGuard(config.allowed_directories)
    fs_guard.install()
    net_guard = NetworkAuditGuard()
    net_guard.install()

    def _build_safe_builtins() -> Dict[str, Any]:
        return build_restricted_builtins(
            authorized_imports=config.authorized_imports,
            allowed_directories=config.allowed_directories,
            import_context_factory=fs_guard.allow_internal_import,
        )

    def _final_answer(answer: Any = "") -> None:
        raise _FinalAnswerSignal(answer)

    namespace: Dict[str, Any] = {}

    def _init_namespace(current_tools: list[str]) -> None:
        namespace.clear()
        namespace["__name__"] = "__sandbox__"
        namespace["__builtins__"] = _build_safe_builtins()
        for name in current_tools:
            namespace[name] = _make_tool_proxy(conn, name)
        namespace["final_answer"] = _final_answer

    _init_namespace(tool_names)

    try:
        while True:
            try:
                msg = conn.recv()
            except EOFError:
                break

            if not isinstance(msg, dict):
                continue

            msg_type = msg.get("type")
            if msg_type == "shutdown":
                break

            if msg_type == "reset":
                _init_namespace(tool_names)
                conn.send({"type": "reset_ack"})
                continue

            if msg_type == "register_tools":
                new_tools = list(msg.get("tool_names", []))
                for name in tool_names:
                    if name not in new_tools and name in namespace:
                        del namespace[name]
                tool_names = new_tools
                for name in tool_names:
                    namespace[name] = _make_tool_proxy(conn, name)
                namespace["final_answer"] = _final_answer
                conn.send({"type": "register_tools_ack"})
                continue

            if msg_type == "execute":
                code = str(msg.get("code", ""))
                stdout_buf = io.StringIO()
                stderr_buf = io.StringIO()

                # Ensure built-in sandbox constructs cannot stay overwritten
                namespace["__builtins__"] = _build_safe_builtins()
                namespace["final_answer"] = _final_answer

                try:
                    with (
                        redirect_stdout(stdout_buf),
                        redirect_stderr(stderr_buf),
                    ):
                        tree = validate_imports_ast(
                            code, config.authorized_imports
                        )
                        validate_builtins_and_attributes_ast(tree)
                        compiled = compile(tree, "<sandbox>", "exec")
                        with fs_guard.enforce(), net_guard.enforce():
                            exec(compiled, namespace, namespace)
                except _FinalAnswerSignal as sig:
                    conn.send(
                        {
                            "type": "final_answer",
                            "value": sig.value,
                            "stdout": stdout_buf.getvalue(),
                            "stderr": stderr_buf.getvalue(),
                        }
                    )
                except KeyboardInterrupt:
                    conn.send(
                        {
                            "type": "control_exception",
                            "exc_type": "KeyboardInterrupt",
                            "code": None,
                            "stdout": stdout_buf.getvalue(),
                            "stderr": stderr_buf.getvalue(),
                        }
                    )
                except SystemExit as exc:
                    conn.send(
                        {
                            "type": "control_exception",
                            "exc_type": "SystemExit",
                            "code": exc.code,
                            "stdout": stdout_buf.getvalue(),
                            "stderr": stderr_buf.getvalue(),
                        }
                    )
                except BaseException as exc:
                    tb_str = traceback.format_exc()
                    conn.send(
                        {
                            "type": "result",
                            "stdout": stdout_buf.getvalue(),
                            "stderr": stderr_buf.getvalue(),
                            "error": f"{type(exc).__name__}: {exc}",
                            "traceback": tb_str,
                        }
                    )
                else:
                    conn.send(
                        {
                            "type": "result",
                            "stdout": stdout_buf.getvalue(),
                            "stderr": stderr_buf.getvalue(),
                            "error": None,
                            "traceback": None,
                        }
                    )
    finally:
        conn.close()


class SandboxWorker:
    """Manages a persistent child worker process for sandboxed execution.

    Variables defined in one `execute()` step remain available in subsequent
    steps within the same worker lifecycle. Communication between the parent
    orchestrator and the child worker uses a bidirectional
    `multiprocessing.Pipe` protocol supporting code execution,
    stdout/stderr/traceback capture, external tool calls (executed in the
    parent process), and `final_answer()`.
    """

    def __init__(
        self,
        config: Optional[SandboxConfig] = None,
        tools: Optional[Dict[str, Callable[..., Any]]] = None,
    ) -> None:
        self.config: SandboxConfig = config or SandboxConfig()
        self._tools: Dict[str, Callable[..., Any]] = (
            dict(tools) if tools else {}
        )
        self._ctx = multiprocessing.get_context("spawn")
        self._parent_conn: Optional[Connection] = None
        self._process: Optional[BaseProcess] = None

    @property
    def is_alive(self) -> bool:
        """Return True if the child worker process is currently running."""
        return self._process is not None and self._process.is_alive()

    def start(self) -> None:
        """Spawn the child worker process if it is not already running."""
        if self.is_alive:
            return

        self.stop()
        parent_conn, child_conn = self._ctx.Pipe(duplex=True)
        proc = self._ctx.Process(
            target=_worker_loop,
            args=(
                child_conn,
                self.config.model_dump(),
                list(self._tools.keys()),
            ),
            daemon=True,
        )
        proc.start()
        child_conn.close()
        self._parent_conn = parent_conn
        self._process = proc

    def stop(self) -> None:
        """Gracefully stop or terminate the child worker process."""
        if self._parent_conn is not None:
            try:
                if self.is_alive:
                    self._parent_conn.send({"type": "shutdown"})
            except (BrokenPipeError, EOFError, OSError):
                pass
            finally:
                try:
                    self._parent_conn.close()
                except OSError:
                    pass
                self._parent_conn = None

        if self._process is not None:
            if self._process.is_alive():
                self._process.join(timeout=1.0)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=1.0)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(timeout=1.0)
            self._process = None

    def restart(self) -> None:
        """Terminate the current child process and spawn a fresh one."""
        self.stop()
        self.start()

    def reset_namespace(self) -> None:
        """Clear all user variables in the child process namespace."""
        if not self.is_alive or self._parent_conn is None:
            self.start()
            return
        self._parent_conn.send({"type": "reset"})
        ack = self._parent_conn.recv()
        if not isinstance(ack, dict) or ack.get("type") != "reset_ack":
            raise RuntimeError("Failed to reset sandbox worker namespace.")

    def register_tools(self, tools: Dict[str, Callable[..., Any]]) -> None:
        """Register or update tool callables exposed to the child namespace."""
        self._tools = dict(tools)
        if self.is_alive and self._parent_conn is not None:
            self._parent_conn.send(
                {
                    "type": "register_tools",
                    "tool_names": list(self._tools.keys()),
                }
            )
            ack = self._parent_conn.recv()
            if (
                not isinstance(ack, dict)
                or ack.get("type") != "register_tools_ack"
            ):
                raise RuntimeError("Failed to update tools in sandbox worker.")

    def execute(self, code: str) -> ExecutionResult:
        """Execute a Python snippet inside the persistent child worker.

        Handles intermediate tool call requests from the child over the pipe,
        returns captured stdout/stderr/tracebacks, captures `final_answer()`,
        and propagates `KeyboardInterrupt` and `SystemExit` to the caller.
        """
        if not self.is_alive or self._parent_conn is None:
            self.start()

        assert self._parent_conn is not None

        try:
            self._parent_conn.send({"type": "execute", "code": code})

            while True:
                msg = self._parent_conn.recv()
                if not isinstance(msg, dict):
                    return ExecutionResult(
                        error="RuntimeError: Invalid message from worker"
                    )

                msg_type = msg.get("type")

                if msg_type == "tool_call":
                    tool_name = str(msg.get("name", ""))
                    args = msg.get("args", ())
                    kwargs = msg.get("kwargs", {})
                    self._handle_tool_call(tool_name, args, kwargs)
                    continue

                if msg_type == "final_answer":
                    val = msg.get("value")
                    return ExecutionResult(
                        stdout=str(msg.get("stdout", "")),
                        stderr=str(msg.get("stderr", "")),
                        error=None,
                        traceback=None,
                        final_answer_called=True,
                        final_answer_value=(None if val is None else str(val)),
                    )

                if msg_type == "control_exception":
                    exc_type = msg.get("exc_type")
                    if exc_type == "KeyboardInterrupt":
                        raise KeyboardInterrupt()
                    if exc_type == "SystemExit":
                        raise SystemExit(msg.get("code"))

                if msg_type == "result":
                    err = msg.get("error")
                    tb = msg.get("traceback")
                    return ExecutionResult(
                        stdout=str(msg.get("stdout", "")),
                        stderr=str(msg.get("stderr", "")),
                        error=None if err is None else str(err),
                        traceback=None if tb is None else str(tb),
                        final_answer_called=False,
                        final_answer_value=None,
                    )

                return ExecutionResult(
                    error=(
                        f"RuntimeError: Unexpected message type '{msg_type}'"
                    )
                )

        except (EOFError, BrokenPipeError) as exc:
            self.stop()
            return ExecutionResult(
                error=(
                    "RuntimeError: Sandbox worker process terminated "
                    f"unexpectedly ({type(exc).__name__})."
                ),
                traceback=None,
            )

    def _handle_tool_call(
        self,
        tool_name: str,
        args: Any,
        kwargs: Any,
    ) -> None:
        """Execute a requested tool in the parent process and reply."""
        assert self._parent_conn is not None

        if tool_name not in self._tools:
            self._parent_conn.send(
                {
                    "status": "error",
                    "error": f"Unknown tool: '{tool_name}'",
                }
            )
            return

        tool_fn = self._tools[tool_name]
        try:
            call_args = args if isinstance(args, (tuple, list)) else ()
            call_kwargs = kwargs if isinstance(kwargs, dict) else {}
            result = tool_fn(*call_args, **call_kwargs)
            self._parent_conn.send({"status": "ok", "result": result})
        except KeyboardInterrupt:
            self._parent_conn.send(
                {
                    "status": "error",
                    "error": "Tool execution interrupted by KeyboardInterrupt",
                }
            )
            raise
        except SystemExit:
            raise
        except Exception as exc:
            self._parent_conn.send(
                {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    def __enter__(self) -> "SandboxWorker":
        self.start()
        return self

    def __exit__(
        self,
        exc_type: Any,
        exc_val: Any,
        exc_tb: Any,
    ) -> None:
        self.stop()
