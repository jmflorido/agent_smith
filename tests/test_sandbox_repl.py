import io
import subprocess
import sys

import pytest

from agent_smith.sandbox.__main__ import build_parser, run_sandbox_cli
from agent_smith.sandbox.repl import SandboxREPL


class TestSandboxREPL:
    """Tests for M2-12: interactive sandbox REPL and CLI flags (§V.2.1)."""

    def test_repl_executes_persistent_entries_and_exits_on_exit_cmd(
        self,
    ) -> None:
        """REPL persists state, evaluates expressions, and exits cleanly."""
        in_buf = io.StringIO(
            "x = 10\n"
            "x + 32\n"
            "def double(n):\n"
            "    return n * 2\n"
            "\n"
            "print(double(x))\n"
            "exit\n"
            "print('must not run after exit')\n"
        )
        out_buf = io.StringIO()
        err_buf = io.StringIO()

        repl = SandboxREPL(
            input_stream=in_buf,
            output_stream=out_buf,
            error_stream=err_buf,
        )
        exit_code = repl.run()

        assert exit_code == 0
        assert err_buf.getvalue() == ""
        output_lines = out_buf.getvalue().splitlines()
        assert "42" in output_lines
        assert "20" in output_lines
        assert "must not run after exit" not in out_buf.getvalue()

    def test_repl_exits_cleanly_on_eof(self) -> None:
        """REPL exits cleanly with code 0 on EOF (Ctrl+D)."""
        in_buf = io.StringIO("a = 5\nprint(a)\n")
        out_buf = io.StringIO()
        err_buf = io.StringIO()

        repl = SandboxREPL(
            input_stream=in_buf,
            output_stream=out_buf,
            error_stream=err_buf,
        )
        assert repl.run() == 0
        assert out_buf.getvalue().strip() == "5"
        assert err_buf.getvalue() == ""

    def test_repl_enforces_security_and_recovers_to_prompt(self) -> None:
        """Security errors print to stderr and REPL returns to the prompt."""
        in_buf = io.StringIO(
            "import os\n"
            "eval('1')\n"
            "open('/etc/passwd')\n"
            "import math\n"
            "print(int(math.sqrt(81)))\n"
            "exit\n"
        )
        out_buf = io.StringIO()
        err_buf = io.StringIO()

        repl = SandboxREPL(
            input_stream=in_buf,
            output_stream=out_buf,
            error_stream=err_buf,
        )
        assert repl.run() == 0
        assert out_buf.getvalue().strip() == "9"
        err_text = err_buf.getvalue()
        assert "SandboxImportError" in err_text
        assert "SandboxSecurityError" in err_text

    def test_repl_exposes_mcp_tools_and_final_answer(self) -> None:
        """REPL makes connected MCP tool wrappers and `final_answer` usable."""
        in_buf = io.StringIO(
            "res = greet('smith')\n"
            "print(res)\n"
            "final_answer(res)\n"
            "exit\n"
        )
        out_buf = io.StringIO()
        err_buf = io.StringIO()

        repl = SandboxREPL(
            tools={"greet": lambda name: f"hello {name}"},
            input_stream=in_buf,
            output_stream=out_buf,
            error_stream=err_buf,
        )
        assert repl.run() == 0
        assert err_buf.getvalue() == ""
        out_text = out_buf.getvalue()
        assert "hello smith" in out_text
        assert "[final_answer] hello smith" in out_text

    @pytest.mark.parametrize(
        "argv,expected_marker",
        [
            ([], "Sandbox configuration applied (defaults)"),
            (
                ["sandbox_template.json"],
                "Sandbox configuration applied (sandbox_template.json)",
            ),
            (
                [
                    "--mcp-stdio",
                    "python mcp_tools_mbpp.py",
                    "sandbox_template.json",
                ],
                "MCP stdio target: python mcp_tools_mbpp.py",
            ),
            (
                ["--mcp-server", "http://localhost:8000/mcp"],
                "MCP HTTP server: http://localhost:8000/mcp",
            ),
            (
                [
                    "--mcp-stdio",
                    "python mcp_tools_swebench.py",
                    "sandbox_template.json",
                ],
                "MCP stdio target: python mcp_tools_swebench.py",
            ),
        ],
    )
    def test_five_subject_example_cli_invocations_work(
        self,
        argv: list[str],
        expected_marker: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """All five example CLI commands from subject.md §V.2.1 work."""
        in_buf = io.StringIO("x = 3\nprint(x * 4)\nexit\n")
        out_buf = io.StringIO()
        err_buf = io.StringIO()

        with caplog.at_level("INFO"):
            exit_code = run_sandbox_cli(
                argv=argv,
                input_stream=in_buf,
                output_stream=out_buf,
                error_stream=err_buf,
            )
        assert exit_code == 0
        assert err_buf.getvalue() == ""
        assert expected_marker in caplog.text
        assert "12" in out_buf.getvalue()

    def test_cli_mutually_exclusive_mcp_flags_rejected(self) -> None:
        """Passing both `--mcp-stdio` and `--mcp-server` fails parsing."""
        parser = build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(
                [
                    "--mcp-stdio",
                    "python mcp_tools_mbpp.py",
                    "--mcp-server",
                    "http://localhost:8000",
                ]
            )

    def test_cli_entrypoint_end_to_end_subprocess(self) -> None:
        """Running `python -m agent_smith.sandbox` via stdin works."""
        proc = subprocess.run(
            [sys.executable, "-m", "agent_smith.sandbox"],
            input="v = 21\nprint(v * 2)\nexit\n",
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0
        assert "Sandbox configuration applied (defaults)" in proc.stderr
        assert "42" in proc.stdout
