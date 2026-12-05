import pytest

from src.agent_smith.sandbox.feedback import (
    format_empty_execution_feedback,
    format_malformed_code_feedback,
    format_no_code_block_feedback,
    format_security_error_feedback,
    format_syntax_or_lint_feedback,
    format_timeout_feedback,
    truncate_output,
)
from src.agent_smith.sandbox.worker import ExecutionResult, SandboxWorker


class TestSandboxOutputTruncationAndFeedback:
    """Tests for M2-11: output truncation and standard sandbox feedback."""

    def test_truncate_output_helper_exact_counts(self) -> None:
        """Truncation preserves N chars and reports `(N of M chars shown)`."""
        short_text, was_trunc = truncate_output("hello", max_chars=10)
        assert short_text == "hello"
        assert was_trunc is False

        long_text = "A" * 250
        truncated, was_trunc = truncate_output(long_text, max_chars=100)
        assert was_trunc is True
        assert truncated.startswith("A" * 100)
        assert "truncated (100 of 250 chars shown)" in truncated

        with pytest.raises(ValueError):
            truncate_output("abc", max_chars=0)

    def test_worker_configurable_max_output_chars_truncates_stdout(
        self,
    ) -> None:
        """`SandboxWorker(max_output_chars=...)` truncates long stdout."""
        with SandboxWorker(max_output_chars=50) as worker:
            res_short = worker.execute("print('short output')")
            assert res_short.success is True
            assert res_short.truncated is False
            assert res_short.stdout == "short output\n"

            res_long = worker.execute("print('Z' * 120)")
            assert res_long.success is True
            assert res_long.truncated is True
            assert res_long.stdout.startswith("Z" * 50)
            # 120 'Z' + 1 '\n' = 121 chars total
            assert "truncated (50 of 121 chars shown)" in res_long.stdout
            assert "truncated (50 of 121 chars shown)" in res_long.observation

        with pytest.raises(ValueError):
            SandboxWorker(max_output_chars=-10)

    def test_acceptance_criteria_llm_never_receives_empty_observation(
        self,
    ) -> None:
        """Acceptance criteria: LLM never receives empty output unexplained."""
        with SandboxWorker() as worker:
            # Silent assignment: stdout/stderr are empty, observation explains
            res_silent = worker.execute("x = 1 + 2")
            assert res_silent.success is True
            assert res_silent.stdout == ""
            assert res_silent.stderr == ""
            assert res_silent.observation != ""
            assert "Execution succeeded with no output" in (
                res_silent.observation
            )
            assert res_silent.combined_output == res_silent.observation

            # Empty code block also returns explicit non-empty observation
            res_empty = worker.execute("")
            assert res_empty.success is True
            assert res_empty.observation != ""
            assert "Execution succeeded with no output" in (
                res_empty.observation
            )

            # `final_answer` without print still produces non-empty observation
            res_fa = worker.execute("final_answer('done')")
            assert res_fa.final_answer_called is True
            assert res_fa.observation != ""
            assert "final_answer()" in res_fa.observation

        # Even a bare default ExecutionResult never yields empty observation
        bare = ExecutionResult()
        assert bare.observation == format_empty_execution_feedback()

    def test_standard_feedback_messages_cover_all_subject_scenarios(
        self,
    ) -> None:
        """Verify standard messages for all §V.1 required feedback cases."""
        no_code = format_no_code_block_feedback()
        assert "no_code_block" in no_code
        assert "```python" in no_code

        malformed = format_malformed_code_feedback(
            "missing closing ``` fence; executed until end of message"
        )
        assert "malformed_code_block" in malformed
        assert "missing closing" in malformed

        timeout_partial = format_timeout_feedback(5.0, partial_stdout="step 1")
        assert "TimeoutError" in timeout_partial
        assert "5s" in timeout_partial
        assert "output is partial" in timeout_partial
        assert "state were lost" in timeout_partial

        timeout_empty = format_timeout_feedback(2.5)
        assert "2.50s" in timeout_empty
        assert "no output was produced before timeout" in timeout_empty

        sec_msg = format_security_error_feedback(
            "Access to /etc/passwd denied", category="filesystem"
        )
        assert "SandboxSecurityError [filesystem]" in sec_msg
        assert "/etc/passwd" in sec_msg

        lint_msg = format_syntax_or_lint_feedback(
            "SyntaxError: invalid syntax at line 12",
            filepath="/testbed/app.py",
        )
        assert "syntax_or_lint_error" in lint_msg
        assert "/testbed/app.py" in lint_msg
        assert "line 12" in lint_msg
