from pathlib import Path

import pytest

from src.agent_smith.models.sandbox_config import SandboxConfig
from src.agent_smith.sandbox.worker import SandboxWorker


class TestSandboxRestrictedBuiltinsAndAttributes:
    """Tests for M2-04: restricted builtins and dangerous attributes."""

    def test_acceptance_criteria_subclasses_and_eval_blocked(self) -> None:
        """Acceptance criteria:
        `().__class__.__base__.__subclasses__()` and `eval('1')` are blocked.
        """
        with SandboxWorker() as worker:
            res_subclasses = worker.execute(
                "().__class__.__base__.__subclasses__()"
            )
            assert res_subclasses.success is False
            assert res_subclasses.error is not None
            assert "SandboxSecurityError" in res_subclasses.error

            res_eval = worker.execute("eval('1')")
            assert res_eval.success is False
            assert res_eval.error is not None
            assert "SandboxSecurityError" in res_eval.error
            assert "eval" in res_eval.error

    @pytest.mark.parametrize(
        "snippet,builtin_name",
        [
            ("eval('1 + 1')", "eval"),
            ("exec('x = 1')", "exec"),
            ("compile('x = 1', '<str>', 'exec')", "compile"),
            ("globals()", "globals"),
            ("locals()", "locals"),
            ("vars()", "vars"),
            ("breakpoint()", "breakpoint"),
            ("input('prompt: ')", "input"),
        ],
    )
    def test_forbidden_builtins_blocked_directly_and_via_aliasing(
        self, snippet: str, builtin_name: str
    ) -> None:
        """Forbidden builtins are blocked in AST and if aliased at runtime."""
        with SandboxWorker() as worker:
            # Direct call blocked by AST validator
            res_direct = worker.execute(snippet)
            assert res_direct.success is False
            assert res_direct.error is not None
            assert "SandboxSecurityError" in res_direct.error
            assert builtin_name in res_direct.error

            # Aliased call blocked at runtime by stub builtin
            res_alias = worker.execute(
                f"fn = {builtin_name}\n"
                "fn()\n"
            )
            assert res_alias.success is False
            assert res_alias.error is not None
            assert "SandboxSecurityError" in res_alias.error
            assert builtin_name in res_alias.error

    @pytest.mark.parametrize(
        "attr_expr",
        [
            "().__class__",
            "object.__subclasses__()",
            "(lambda: None).__globals__",
            "(lambda: None).__code__",
            "(lambda: None).__closure__",
            "int.__mro__",
            "int.__bases__",
            "int.__base__",
            "int.__dict__",
            "__builtins__",
            "(x for x in [1]).gi_frame",
            "(x for x in [1]).gi_code",
        ],
    )
    def test_dangerous_attributes_rejected_in_ast(
        self, attr_expr: str
    ) -> None:
        """Dangerous dunder and frame attributes are rejected in AST."""
        with SandboxWorker() as worker:
            res = worker.execute(attr_expr)
            assert res.success is False, f"Expected block for: {attr_expr}"
            assert res.error is not None
            assert "SandboxSecurityError" in res.error

    def test_getattr_setattr_delattr_cannot_bypass_attribute_blocks(
        self,
    ) -> None:
        """Dynamic string access via getattr/setattr/delattr is blocked."""
        with SandboxWorker() as worker:
            for attr_name in (
                "__subclasses__",
                "__globals__",
                "__builtins__",
                "__code__",
                "__mro__",
                "__class__",
                "__base__",
                "__bases__",
                "gi_frame",
                "f_globals",
            ):
                # Split string so AST literal check is bypassed and runtime
                # guard in `_safe_getattr` is exercised
                half = len(attr_name) // 2
                part1, part2 = attr_name[:half], attr_name[half:]
                res = worker.execute(
                    f"name = '{part1}' + '{part2}'\n"
                    "getattr((), name)\n"
                )
                assert res.success is False, f"Expected block for {attr_name}"
                assert res.error is not None
                assert "blocked" in res.error

            res_set = worker.execute(
                "class A: pass\n"
                "a = A()\n"
                "setattr(a, '__cl' + 'ass__', int)\n"
            )
            assert res_set.success is False
            assert res_set.error is not None
            assert "SandboxSecurityError" in res_set.error

            res_del = worker.execute(
                "class A: pass\n"
                "a = A()\n"
                "delattr(a, '__di' + 'ct__')\n"
            )
            assert res_del.success is False
            assert res_del.error is not None
            assert "SandboxSecurityError" in res_del.error

    def test_unrestricted_open_blocked_outside_allowed_directories(
        self, tmp_path: Path
    ) -> None:
        """`open` is restricted to `allowed_directories`."""
        allowed_dir = tmp_path / "allowed"
        allowed_dir.mkdir()
        outside_file = tmp_path / "secret.txt"
        outside_file.write_text("top-secret", encoding="utf-8")

        config = SandboxConfig(allowed_directories=[str(allowed_dir)])
        with SandboxWorker(config=config) as worker:
            # Reading /etc/passwd or outside_file is blocked
            res_etc = worker.execute("open('/etc/passwd').read()")
            assert res_etc.success is False
            assert res_etc.error is not None
            assert "SandboxSecurityError" in res_etc.error

            res_outside = worker.execute(f"open({str(outside_file)!r}).read()")
            assert res_outside.success is False
            assert res_outside.error is not None
            assert "SandboxSecurityError" in res_outside.error

            # Path traversal `..` out of allowed_dir is blocked
            traversal_path = f"{allowed_dir}/../secret.txt"
            res_traversal = worker.execute(f"open({traversal_path!r}).read()")
            assert res_traversal.success is False
            assert res_traversal.error is not None
            assert "SandboxSecurityError" in res_traversal.error

            # Writing and reading inside allowed_dir works
            inside_file = allowed_dir / "ok.txt"
            inside_str = str(inside_file)
            res_ok = worker.execute(
                f"with open({inside_str!r}, 'w', encoding='utf-8') as f:\n"
                "    f.write('hello sandbox')\n"
                f"with open({inside_str!r}, 'r', encoding='utf-8') as f:\n"
                "    print(f.read())\n"
            )
            assert res_ok.success is True
            assert res_ok.stdout.strip() == "hello sandbox"
