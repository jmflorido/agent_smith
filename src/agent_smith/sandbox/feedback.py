from typing import Optional, Tuple

from utils.constants import Constants


def truncate_output(
    text: str,
    max_chars: int = Constants.DEFAULT_MAX_OUTPUT_CHARS,
) -> Tuple[str, bool]:
    """Truncate `text` to `max_chars` characters with an explicit notice.

    Args:
        text: Raw output string to check/truncate.
        max_chars: Maximum number of original characters to preserve (must be
            strictly positive).

    Returns:
        A tuple `(result_text, was_truncated)`. When `len(text) <= max_chars`,
        returns `(text, False)` untouched. Otherwise returns the first
        `max_chars` characters followed by a standardized notice stating
        `truncated (N of M chars)` so the LLM is never left guessing (§V.1).
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be a positive integer.")

    total_len = len(text)
    if total_len <= max_chars:
        return text, False

    notice = (
        f"\n... [Output truncated ({max_chars} of {total_len} chars shown). "
        "Narrow your print/query or inspect a smaller slice to see more.]"
    )
    return text[:max_chars] + notice, True


def format_timeout_feedback(
    max_time_seconds: float,
    partial_stdout: str = "",
    partial_stderr: str = "",
) -> str:
    """Build standard feedback when execution hits sandbox timeout (§V.1)."""
    timeout_label = (
        f"{int(max_time_seconds)}s"
        if float(max_time_seconds).is_integer()
        else f"{max_time_seconds:.2f}s"
    )
    has_partial = bool(partial_stdout or partial_stderr)
    partial_note = (
        "output is partial"
        if has_partial
        else "no output was produced before timeout"
    )
    return (
        f"TimeoutError: Execution exceeded the maximum allowed time of "
        f"{timeout_label} ({partial_note}). The sandbox worker process "
        f"was terminated and relaunched; all previously defined variables "
        f"and in-memory state were lost."
    )


def format_security_error_feedback(
    reason: str,
    category: Optional[str] = None,
) -> str:
    """Build standard feedback when a sandbox security policy blocks code."""
    prefix = (
        f"SandboxSecurityError [{category}]"
        if category
        else "SandboxSecurityError"
    )
    clean_reason = reason.strip()
    if clean_reason.startswith("SandboxSecurityError") or (
        clean_reason.startswith("SandboxImportError")
    ):
        return clean_reason
    return f"{prefix}: {clean_reason}"


def format_no_code_block_feedback() -> str:
    """Build standard feedback when no valid code block was found (§V.1)."""
    return (
        "SandboxFeedback [no_code_block]: No valid executable Python code "
        "block was found in your previous response. Wrap your code inside a "
        "fenced ```python ... ``` block (or a supported tool call format) "
        "and try again."
    )


def format_malformed_code_feedback(explanation: str) -> str:
    """Build feedback when a malformed block was interpreted anyway (§V.1)."""
    return (
        "SandboxFeedback [malformed_code_block]: Your code block was "
        f"malformed but was interpreted anyway ({explanation.strip()}). "
        "Please follow the standard ```python ... ``` format in future steps."
    )


def format_syntax_or_lint_feedback(
    detail: str,
    filepath: Optional[str] = None,
) -> str:
    """Build feedback when an edit causes a syntax or lint error (§V.1)."""
    target = f" in '{filepath}'" if filepath else ""
    return (
        f"SandboxFeedback [syntax_or_lint_error]: The edit{target} "
        f"introduced a syntax or lint violation:\n{detail.strip()}"
    )


def format_empty_execution_feedback() -> str:
    """Build standard feedback when code succeeded without printing anything.

    Ensures the LLM never receives an empty observation without explanation.
    """
    return (
        "[Execution succeeded with no output. State has been preserved in "
        "the sandbox namespace; use print(...) to inspect values or call "
        "final_answer(...) when the task is complete.]"
    )
