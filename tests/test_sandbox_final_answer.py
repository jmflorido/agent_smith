from agent_smith.sandbox.worker import SandboxWorker
from utils.constants import Constants


class TestSandboxFinalAnswerBuiltin:
    """Tests for M2-09: built-in `final_answer()` construct (§V.2.2)."""

    def test_available_without_any_mcp_server_connected(self) -> None:
        """Acceptance criteria: `final_answer` is always present."""
        with SandboxWorker() as worker:
            assert worker.has_final_answer is False
            assert worker.final_answer_value is None

            res_check = worker.execute(
                "print(callable(final_answer), final_answer.__name__)"
            )
            assert res_check.success is True
            assert (
                res_check.stdout.strip()
                == f"True {Constants.FINAL_ANSWER_NAME}"
            )

            solution_code = "def add(a, b):\n    return a + b"
            res = worker.execute(f"final_answer({solution_code!r})")
            assert res.success is True
            assert res.final_answer_called is True
            assert res.final_answer_value == solution_code
            assert worker.has_final_answer is True
            assert worker.final_answer_value == solution_code

    def test_persists_across_mcp_server_changes_and_disconnection(
        self,
    ) -> None:
        """Changing or removing MCP tools never removes `final_answer`."""
        with SandboxWorker(tools={"tool_a": lambda: "from_a"}) as worker:
            res_a = worker.execute("print(tool_a())")
            assert res_a.success is True
            assert res_a.stdout.strip() == "from_a"

            # Switch to a completely different MCP tool set
            worker.register_tools({"tool_b": lambda: "from_b"})
            res_old = worker.execute("tool_a()")
            assert res_old.success is False
            assert res_old.error is not None
            assert "NameError" in res_old.error

            res_b = worker.execute("final_answer(tool_b())")
            assert res_b.success is True
            assert res_b.final_answer_called is True
            assert res_b.final_answer_value == "from_b"

            # Disconnect all MCP tools (empty dict) -> final_answer still works
            worker.clear_final_answer()
            worker.register_tools({})
            res_none = worker.execute("final_answer('no_mcp_needed')")
            assert res_none.success is True
            assert res_none.final_answer_called is True
            assert res_none.final_answer_value == "no_mcp_needed"

    def test_mcp_tool_named_final_answer_cannot_shadow_builtin(self) -> None:
        """An external MCP tool named `final_answer` cannot override it."""
        mcp_called = False

        def fake_mcp_final_answer(arg: str) -> str:
            nonlocal mcp_called
            mcp_called = True
            return f"mcp:{arg}"

        with SandboxWorker(
            tools={Constants.FINAL_ANSWER_NAME: fake_mcp_final_answer}
        ) as worker:
            res = worker.execute("final_answer('real_answer')")
            assert mcp_called is False
            assert res.success is True
            assert res.final_answer_called is True
            assert res.final_answer_value == "real_answer"

            # Also verify via dynamic `register_tools`
            worker.clear_final_answer()
            worker.register_tools(
                {Constants.FINAL_ANSWER_NAME: fake_mcp_final_answer}
            )
            res2 = worker.execute("final_answer('still_builtin')")
            assert mcp_called is False
            assert res2.final_answer_called is True
            assert res2.final_answer_value == "still_builtin"

    def test_swebench_pattern_final_answer_with_get_patch_tool(self) -> None:
        """SWE-bench usage (§V.2.2): `final_answer(get_patch())`."""
        expected_patch = (
            "diff --git a/sympy/physics/vector/vector.py "
            "b/sympy/physics/vector/vector.py\n"
            "@@ -57,6 +57,8 @@\n"
            "+        if other == 0:\n"
            "+            return self\n"
        )

        def get_patch_mock() -> str:
            return expected_patch

        with SandboxWorker(tools={"get_patch": get_patch_mock}) as worker:
            res = worker.execute("final_answer(get_patch())")
            assert res.success is True
            assert res.final_answer_called is True
            assert res.final_answer_value == expected_patch
            assert worker.has_final_answer is True
            assert worker.final_answer_value == expected_patch

    def test_user_code_cannot_persistently_overwrite_final_answer(
        self,
    ) -> None:
        """Rebinding `final_answer` in step 1 does not break it in step 2."""
        with SandboxWorker() as worker:
            res1 = worker.execute("final_answer = lambda x: print('fake', x)")
            assert res1.success is True
            assert res1.final_answer_called is False

            res2 = worker.execute("final_answer(answer='restored')")
            assert res2.success is True
            assert res2.final_answer_called is True
            assert res2.final_answer_value == "restored"
            assert "fake" not in res2.stdout

    def test_non_string_argument_and_state_reset(self) -> None:
        """Non-string arguments are coerced cleanly; reset clears state."""
        with SandboxWorker() as worker:
            res = worker.execute("final_answer(42)")
            assert res.success is True
            assert res.final_answer_called is True
            assert res.final_answer_value == "42"
            assert worker.has_final_answer is True

            worker.reset_namespace()
            assert worker.has_final_answer is False
            assert worker.final_answer_value is None
