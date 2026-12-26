import encodings.idna  # noqa: F401
import io
import multiprocessing
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import Any, Callable, Dict, Optional

from agent_smith.models.sandbox_config import SandboxConfig
from agent_smith.sandbox.builtins_guard import (
    build_restricted_builtins,
    validate_builtins_and_attributes_ast,
)
from agent_smith.sandbox.feedback import (
    format_empty_execution_feedback,
    format_timeout_feedback,
    truncate_output,
)
from agent_smith.sandbox.filesystem_guard import FilesystemAuditGuard
from agent_smith.sandbox.imports_guard import validate_imports_ast
from agent_smith.sandbox.memory_guard import (
    MemoryLimitGuard,
    format_memory_limit_error,
    validate_memory_ast,
)
from agent_smith.sandbox.network_guard import NetworkAuditGuard
from utils.constants import Constants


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
        timed_out: True if execution exceeded `max_execution_time_seconds`
            and the child worker process had to be killed and relaunched.
    """

    stdout: str = ""
    stderr: str = ""
    error: Optional[str] = None
    traceback: Optional[str] = None
    final_answer_called: bool = False
    final_answer_value: Optional[str] = None
    timed_out: bool = False
    memory_exceeded: bool = False
    truncated: bool = False

    @property
    def success(self) -> bool:
        """Return True if the code executed without raising an exception."""
        return (
            self.error is None
            and not self.timed_out
            and not self.memory_exceeded
        )

    @property
    def combined_output(self) -> str:
        """Return combined stdout, stderr, and traceback for observations.

        Never returns an empty string: if execution succeeded without emitting
        output, returns an explicit feedback message so the LLM is never left
        guessing (§V.1).
        """
        parts = []
        if self.stdout:
            parts.append(self.stdout)
        if self.stderr:
            parts.append(self.stderr)
        if self.traceback:
            parts.append(self.traceback)
        elif self.error:
            parts.append(self.error)
        if not parts:
            if self.final_answer_called:
                return "[final_answer() called successfully.]"
            return format_empty_execution_feedback()
        return "\n".join(parts)

    @property
    def observation(self) -> str:
        """Return the guaranteed non-empty observation text for the LLM."""
        return self.combined_output


class _PipeTeeStream(io.TextIOBase):
    """Stream that buffers output locally and forwards chunks over the pipe.

    Used inside the child worker so that if the parent kills the child on
    an execution timeout, any stdout/stderr emitted prior to the timeout
    is already available in the parent process as partial output.
    """

    def __init__(self, conn: Connection, stream_name: str) -> None:
        super().__init__()
        self._conn = conn
        self._stream_name = stream_name
        self._buffer = io.StringIO()

    def write(self, s: str) -> int:
        if not s:
            return 0
        written = self._buffer.write(s)
        try:
            self._conn.send(
                {
                    "type": "stream",
                    "stream": self._stream_name,
                    "data": s,
                }
            )
        except (BrokenPipeError, EOFError, OSError):
            pass
        return written

    def flush(self) -> None:
        self._buffer.flush()

    def getvalue(self) -> str:
        return self._buffer.getvalue()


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
    mem_guard = MemoryLimitGuard(config.max_memory_mb)
    mem_guard.install()

    def _build_safe_builtins() -> Dict[str, Any]:
        return build_restricted_builtins(
            authorized_imports=config.authorized_imports,
            allowed_directories=config.allowed_directories,
            import_context_factory=fs_guard.allow_internal_import,
        )

    def _final_answer(answer: Any = "") -> None:
        """Signal task completion to the agent loop with the final answer."""
        raise _FinalAnswerSignal(answer)

    _final_answer.__name__ = Constants.FINAL_ANSWER_NAME
    _final_answer.__qualname__ = Constants.FINAL_ANSWER_NAME

    namespace: Dict[str, Any] = {}

    def _init_namespace(current_tools: list[str]) -> None:
        namespace.clear()
        namespace["__name__"] = Constants.SANDBOX_NAMESPACE_NAME
        namespace["__builtins__"] = _build_safe_builtins()
        for name in current_tools:
            if name == Constants.FINAL_ANSWER_NAME:
                continue
            namespace[name] = _make_tool_proxy(conn, name)
        namespace[Constants.FINAL_ANSWER_NAME] = _final_answer

    _init_namespace(tool_names)

    try:
        while True:
            try:
                msg = conn.recv()
            except (EOFError, KeyboardInterrupt):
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
                new_tools = [
                    name
                    for name in msg.get("tool_names", [])
                    if name != Constants.FINAL_ANSWER_NAME
                ]
                for name in tool_names:
                    if (
                        name != Constants.FINAL_ANSWER_NAME
                        and name not in new_tools
                        and name in namespace
                    ):
                        del namespace[name]
                tool_names = new_tools
                for name in tool_names:
                    namespace[name] = _make_tool_proxy(conn, name)
                namespace[Constants.FINAL_ANSWER_NAME] = _final_answer
                conn.send({"type": "register_tools_ack"})
                continue

            if msg_type == "execute":
                code = str(msg.get("code", ""))
                stdout_buf = _PipeTeeStream(conn, "stdout")
                stderr_buf = _PipeTeeStream(conn, "stderr")

                # Ensure built-in sandbox constructs cannot stay overwritten
                namespace["__builtins__"] = _build_safe_builtins()
                namespace[Constants.FINAL_ANSWER_NAME] = _final_answer

                try:
                    with (
                        redirect_stdout(stdout_buf),
                        redirect_stderr(stderr_buf),
                    ):
                        tree = validate_imports_ast(
                            code, config.authorized_imports
                        )
                        validate_builtins_and_attributes_ast(tree)
                        validate_memory_ast(tree, config.max_memory_mb)
                        compiled = compile(
                            tree, Constants.SANDBOX_FILENAME, "exec"
                        )
                        with (
                            fs_guard.enforce(),
                            net_guard.enforce(),
                            mem_guard.enforce(),
                        ):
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
                except KeyboardInterrupt as exc:
                    safe_args = tuple(
                        (
                            arg
                            if isinstance(
                                arg, (str, int, float, bool, type(None))
                            )
                            else str(arg)
                        )
                        for arg in exc.args
                    )
                    conn.send(
                        {
                            "type": "control_exception",
                            "exc_type": "KeyboardInterrupt",
                            "args": safe_args,
                            "code": None,
                            "stdout": stdout_buf.getvalue(),
                            "stderr": stderr_buf.getvalue(),
                        }
                    )
                except SystemExit as exc:
                    raw_code = exc.code
                    safe_code: Any = (
                        raw_code
                        if isinstance(raw_code, (int, str, type(None)))
                        else str(raw_code)
                    )
                    conn.send(
                        {
                            "type": "control_exception",
                            "exc_type": "SystemExit",
                            "args": (),
                            "code": safe_code,
                            "stdout": stdout_buf.getvalue(),
                            "stderr": stderr_buf.getvalue(),
                        }
                    )
                except MemoryError as exc:
                    tb_str = traceback.format_exc()
                    err_msg = format_memory_limit_error(
                        config.max_memory_mb,
                        detail=str(exc) if str(exc) else None,
                    )
                    conn.send(
                        {
                            "type": "result",
                            "stdout": stdout_buf.getvalue(),
                            "stderr": stderr_buf.getvalue(),
                            "error": err_msg,
                            "traceback": tb_str,
                            "memory_exceeded": True,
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
        max_output_chars: int = Constants.DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        if max_output_chars <= 0:
            raise ValueError("max_output_chars must be a positive integer.")
        self.config: SandboxConfig = config or SandboxConfig()
        self.max_output_chars: int = max_output_chars
        self._tools: Dict[str, Callable[..., Any]] = (
            {
                k: v
                for k, v in tools.items()
                if k != Constants.FINAL_ANSWER_NAME
            }
            if tools
            else {}
        )
        self._ctx = multiprocessing.get_context(
            Constants.WORKER_MP_START_METHOD
        )
        self._parent_conn: Optional[Connection] = None
        self._process: Optional[BaseProcess] = None
        self._final_answer_called: bool = False
        self._final_answer_value: Optional[str] = None

    @property
    def is_alive(self) -> bool:
        """Return True if the child worker process is currently running."""
        return self._process is not None and self._process.is_alive()

    @property
    def has_final_answer(self) -> bool:
        """Return True if `final_answer()` has been called in this session."""
        return self._final_answer_called

    @property
    def final_answer_value(self) -> Optional[str]:
        """Return the last value passed to `final_answer()`, or None."""
        return self._final_answer_value

    def clear_final_answer(self) -> None:
        """Clear any previously captured `final_answer()` completion state."""
        self._final_answer_called = False
        self._final_answer_value = None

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
                self._process.join(
                    timeout=Constants.WORKER_JOIN_TIMEOUT_SECONDS
                )
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(
                    timeout=Constants.WORKER_JOIN_TIMEOUT_SECONDS
                )
            if self._process.is_alive():
                self._process.kill()
                self._process.join(
                    timeout=Constants.WORKER_JOIN_TIMEOUT_SECONDS
                )
            self._process = None

    def restart(self) -> None:
        """Terminate the current child process and spawn a fresh one."""
        self.clear_final_answer()
        self.stop()
        self.start()

    def reset_namespace(self) -> None:
        """Clear all user variables in the child process namespace."""
        self.clear_final_answer()
        if not self.is_alive or self._parent_conn is None:
            self.start()
            return
        self._parent_conn.send({"type": "reset"})
        ack = self._parent_conn.recv()
        if not isinstance(ack, dict) or ack.get("type") != "reset_ack":
            raise RuntimeError("Failed to reset sandbox worker namespace.")

    def register_tools(self, tools: Dict[str, Callable[..., Any]]) -> None:
        """Register or update tool callables exposed to the child namespace.

        `final_answer` is a built-in sandbox construct (§V.2.2) and cannot be
        overridden or removed by MCP tool registration.
        """
        self._tools = {
            k: v for k, v in tools.items() if k != Constants.FINAL_ANSWER_NAME
        }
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

    def execute(
        self,
        code: str,
        timeout_seconds: Optional[float] = None,
    ) -> ExecutionResult:
        """Execute a Python snippet inside the persistent child worker.

        - Enforces `timeout_seconds` (defaults to
          `self.config.max_execution_time_seconds`) strictly on sandboxed code
          execution. Time spent inside parent-side MCP tool calls does NOT
          count toward the sandbox timeout (§V.2).
        - If the timeout is exceeded, kills and relaunches the child worker,
          returning any partial stdout/stderr captured so far along with an
          explicit warning that the execution timed out and the namespace
          state was reset.
        - Propagates `KeyboardInterrupt` and `SystemExit` to the caller.
        """
        if not self.is_alive or self._parent_conn is None:
            self.start()

        assert self._parent_conn is not None

        max_time = (
            float(timeout_seconds)
            if timeout_seconds is not None
            else float(self.config.max_execution_time_seconds)
        )
        remaining_time = max_time
        partial_stdout: list[str] = []
        partial_stderr: list[str] = []

        try:
            self._parent_conn.send({"type": "execute", "code": code})

            while True:
                wait_slice = max(0.0, remaining_time)
                poll_start = time.monotonic()
                has_msg = self._parent_conn.poll(wait_slice)
                elapsed = time.monotonic() - poll_start
                remaining_time -= elapsed

                if not has_msg:
                    return self._handle_timeout(
                        max_time=max_time,
                        partial_stdout="".join(partial_stdout),
                        partial_stderr="".join(partial_stderr),
                    )

                msg = self._parent_conn.recv()
                if not isinstance(msg, dict):
                    return ExecutionResult(
                        error="RuntimeError: Invalid message from worker"
                    )

                msg_type = msg.get("type")

                if msg_type == "stream":
                    stream_name = msg.get("stream")
                    data = str(msg.get("data", ""))
                    if stream_name == "stdout":
                        partial_stdout.append(data)
                    elif stream_name == "stderr":
                        partial_stderr.append(data)
                    continue

                if msg_type == "tool_call":
                    tool_name = str(msg.get("name", ""))
                    args = msg.get("args", ())
                    kwargs = msg.get("kwargs", {})
                    # MCP tool actions happen outside the sandbox and are NOT
                    # subject to the sandbox timeout (§V.2): we do not deduct
                    # tool execution duration from `remaining_time`.
                    self._handle_tool_call(tool_name, args, kwargs)
                    continue

                if msg_type == "final_answer":
                    val = msg.get("value")
                    captured = None if val is None else str(val)
                    self._final_answer_called = True
                    self._final_answer_value = captured
                    return self._build_result(
                        stdout=str(msg.get("stdout", "")),
                        stderr=str(msg.get("stderr", "")),
                        error=None,
                        traceback_str=None,
                        final_answer_called=True,
                        final_answer_value=captured,
                    )

                if msg_type == "control_exception":
                    exc_type = msg.get("exc_type")
                    if exc_type == "KeyboardInterrupt":
                        raw_args = msg.get("args", ())
                        exc_args = (
                            tuple(raw_args)
                            if isinstance(raw_args, (tuple, list))
                            else ()
                        )
                        raise KeyboardInterrupt(*exc_args)
                    if exc_type == "SystemExit":
                        raise SystemExit(msg.get("code"))

                if msg_type == "result":
                    err = msg.get("error")
                    tb = msg.get("traceback")
                    mem_exc = bool(msg.get("memory_exceeded", False))
                    return self._build_result(
                        stdout=str(msg.get("stdout", "")),
                        stderr=str(msg.get("stderr", "")),
                        error=None if err is None else str(err),
                        traceback_str=None if tb is None else str(tb),
                        final_answer_called=False,
                        final_answer_value=None,
                        memory_exceeded=mem_exc,
                    )

                return ExecutionResult(
                    error=(
                        f"RuntimeError: Unexpected message type '{msg_type}'"
                    )
                )

        except KeyboardInterrupt:
            self.stop()
            raise
        except SystemExit:
            self.stop()
            raise
        except (EOFError, BrokenPipeError):
            exitcode = (
                self._process.exitcode if self._process is not None else None
            )
            self.restart()
            err_msg = format_memory_limit_error(
                self.config.max_memory_mb,
                detail=(
                    f"worker process terminated abnormally "
                    f"(exitcode={exitcode})"
                ),
                worker_restarted=True,
            )
            return self._build_result(
                stdout="".join(partial_stdout),
                stderr="".join(partial_stderr),
                error=err_msg,
                traceback_str=None,
                memory_exceeded=True,
            )

    def _build_result(
        self,
        stdout: str = "",
        stderr: str = "",
        error: Optional[str] = None,
        traceback_str: Optional[str] = None,
        final_answer_called: bool = False,
        final_answer_value: Optional[str] = None,
        timed_out: bool = False,
        memory_exceeded: bool = False,
    ) -> ExecutionResult:
        """Apply configurable output truncation and construct result."""
        out_text, out_trunc = truncate_output(stdout, self.max_output_chars)
        err_text, err_trunc = truncate_output(stderr, self.max_output_chars)
        tb_text: Optional[str] = traceback_str
        tb_trunc = False
        if traceback_str is not None:
            tb_text, tb_trunc = truncate_output(
                traceback_str, self.max_output_chars
            )
        return ExecutionResult(
            stdout=out_text,
            stderr=err_text,
            error=error,
            traceback=tb_text,
            final_answer_called=final_answer_called,
            final_answer_value=final_answer_value,
            timed_out=timed_out,
            memory_exceeded=memory_exceeded,
            truncated=(out_trunc or err_trunc or tb_trunc),
        )

    def _handle_timeout(
        self,
        max_time: float,
        partial_stdout: str,
        partial_stderr: str,
    ) -> ExecutionResult:
        """Kill the runaway child worker, relaunch it, and return feedback."""
        if self._process is not None and self._process.is_alive():
            self._process.kill()
            self._process.join(timeout=Constants.WORKER_JOIN_TIMEOUT_SECONDS)
        self.restart()

        notice = format_timeout_feedback(
            max_time_seconds=max_time,
            partial_stdout=partial_stdout,
            partial_stderr=partial_stderr,
        )
        return self._build_result(
            stdout=partial_stdout,
            stderr=partial_stderr,
            error=notice,
            traceback_str=None,
            final_answer_called=False,
            final_answer_value=None,
            timed_out=True,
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
            try:
                self._parent_conn.send(
                    {
                        "status": "error",
                        "error": (
                            "Tool execution interrupted by KeyboardInterrupt"
                        ),
                    }
                )
            except (BrokenPipeError, EOFError, OSError):
                pass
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
