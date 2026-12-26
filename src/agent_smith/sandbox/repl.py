import ast
import codeop
import sys
from typing import Any, Callable, Dict, Optional, TextIO

from agent_smith.models.sandbox_config import SandboxConfig
from agent_smith.sandbox.worker import ExecutionResult, SandboxWorker
from utils.constants import Constants


def _prepare_repl_code(source: str) -> str:
    """Wrap a single bare expression so its non-None result is printed.

    Statements (assignments, imports, loops, definitions) and invalid syntax
    are returned unchanged so the sandbox worker handles them directly.
    """
    try:
        tree = ast.parse(
            source, filename=Constants.SANDBOX_FILENAME, mode="exec"
        )
    except SyntaxError:
        return source

    if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
        return (
            f"__repl_result__ = ({source.strip()})\n"
            "if __repl_result__ is not None:\n"
            "    print(repr(__repl_result__))\n"
            "del __repl_result__\n"
        )
    return source


class SandboxREPL:
    """Interactive REPL executing user code inside `SandboxWorker` (§V.2.1).

    Enforces all configured sandbox restrictions (imports, builtins,
    filesystem, network, timeout, memory) with persistent namespace state,
    connected MCP tool wrappers, and built-in `final_answer`. Exits cleanly
    on `exit` or EOF (Ctrl+D).
    """

    def __init__(
        self,
        config: Optional[SandboxConfig] = None,
        tools: Optional[Dict[str, Callable[..., Any]]] = None,
        max_output_chars: int = Constants.DEFAULT_MAX_OUTPUT_CHARS,
        prompt: str = Constants.REPL_PROMPT,
        continuation_prompt: str = Constants.REPL_CONTINUATION_PROMPT,
        input_stream: Optional[TextIO] = None,
        output_stream: Optional[TextIO] = None,
        error_stream: Optional[TextIO] = None,
    ) -> None:
        self.config: SandboxConfig = config or SandboxConfig()
        self.tools: Dict[str, Callable[..., Any]] = (
            dict(tools) if tools else {}
        )
        self.max_output_chars: int = max_output_chars
        self.prompt: str = prompt
        self.continuation_prompt: str = continuation_prompt
        self._in: TextIO = (
            input_stream if input_stream is not None else sys.stdin
        )
        self._out: TextIO = (
            output_stream if output_stream is not None else sys.stdout
        )
        self._err: TextIO = (
            error_stream if error_stream is not None else sys.stderr
        )

    def _read_line(self, prompt_text: str) -> Optional[str]:
        """Read a single line from `_in`, returning None on EOF."""
        is_tty = bool(getattr(self._in, "isatty", lambda: False)())
        if is_tty and self._in is sys.stdin and self._out is sys.stdout:
            try:
                return input(prompt_text)
            except EOFError:
                self._out.write("\n")
                self._out.flush()
                return None

        if is_tty:
            self._out.write(prompt_text)
            self._out.flush()
        try:
            raw = self._in.readline()
        except (EOFError, OSError):
            return None
        if raw == "":
            return None
        return raw.rstrip("\r\n")

    def _read_entry(self) -> Optional[str]:
        """Read a complete Python entry (single-line or multi-line block)."""
        lines: list[str] = []
        current_prompt = self.prompt

        while True:
            line = self._read_line(current_prompt)
            if line is None:
                if not lines:
                    return None
                return "\n".join(lines)

            stripped = line.strip()
            if not lines:
                if not stripped:
                    return ""
                if stripped in Constants.REPL_EXIT_COMMANDS:
                    return None

            lines.append(line)
            source = "\n".join(lines)

            # A blank line terminates an indented multi-line block
            if len(lines) > 1 and stripped == "":
                return source

            try:
                compiled = codeop.compile_command(
                    source, Constants.SANDBOX_FILENAME, "exec"
                )
            except (SyntaxError, OverflowError, ValueError):
                # Let the sandbox worker report the exact syntax error
                return source

            if compiled is not None:
                # Single-line complete statement or expression
                if len(lines) == 1:
                    return source
                # Multi-line block: wait for trailing blank line if still
                # indented; otherwise ready to execute
                if not line.startswith((" ", "\t")):
                    return source

            current_prompt = self.continuation_prompt

    def _display_result(self, result: ExecutionResult) -> None:
        """Render execution stdout, stderr, errors, or final_answer."""
        if result.stdout:
            out_text = result.stdout
            if not out_text.endswith("\n"):
                out_text += "\n"
            self._out.write(out_text)
            self._out.flush()

        if result.stderr:
            err_text = result.stderr
            if not err_text.endswith("\n"):
                err_text += "\n"
            self._err.write(err_text)
            self._err.flush()

        if result.final_answer_called:
            self._out.write(f"[final_answer] {result.final_answer_value}\n")
            self._out.flush()
            return

        if not result.success:
            msg = result.error or result.traceback or "Execution failed."
            if not msg.endswith("\n"):
                msg += "\n"
            self._err.write(msg)
            self._err.flush()

    def run(self) -> int:
        """Run the interactive REPL loop until `exit` or EOF (Ctrl+D)."""
        with SandboxWorker(
            config=self.config,
            tools=self.tools,
            max_output_chars=self.max_output_chars,
        ) as worker:
            while True:
                try:
                    entry = self._read_entry()
                except KeyboardInterrupt:
                    self._out.write("\nKeyboardInterrupt\n")
                    self._out.flush()
                    continue

                if entry is None:
                    return 0

                if not entry.strip():
                    continue

                code_to_run = _prepare_repl_code(entry)
                try:
                    result = worker.execute(code_to_run)
                except KeyboardInterrupt:
                    self._err.write("\nKeyboardInterrupt\n")
                    self._err.flush()
                    continue
                except SystemExit as exc:
                    code = exc.code
                    return int(code) if isinstance(code, int) else 0

                self._display_result(result)
