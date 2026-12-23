"""Tests for the exponential backoff of the LLM client."""

import random
import time

from agent_smith.llm.openai_sdk_comp import LLM


def test_backoff_grows_and_max(monkeypatch):
    """Check that the wait doubles on each failure and stops at the cap.

    `time.sleep` is replaced to record the waits without sleeping, and
    the jitter is set to 0 so the values are exact. The instance is
    built without `__init__` to avoid loading the real configuration.

    Args:
        monkeypatch (pytest.MonkeyPatch): Pytest fixture to patch
            `time.sleep` and `random.uniform` during the test.
    """
    sleeps = []

    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(random, "uniform", lambda a, b: 0)

    llm = LLM.__new__(LLM)

    for failure in range(1, 6):
        llm._backoff(
            failures=failure,
            elapsed_time=0,
            max_proc_time=120,
        )

    assert sleeps == [2, 4, 8, 12, 12]
