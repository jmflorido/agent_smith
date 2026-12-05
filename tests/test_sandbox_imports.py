import pytest

from src.agent_smith.models.sandbox_config import SandboxConfig
from src.agent_smith.sandbox.imports_guard import (
    SandboxImportError,
    is_module_authorized,
    validate_imports_ast,
)
from src.agent_smith.sandbox.worker import SandboxWorker


class TestSandboxImportsAllowlist:
    """Tests for M2-03: import allowlist via AST validation and __import__."""

    def test_acceptance_criteria_os_subprocess_blocked_and_math_works(
        self,
    ) -> None:
        """Acceptance criteria:
        `import os`, `__import__('os')`, and `from subprocess import run`
        fail with a clear message; `import math` works.
        """
        with SandboxWorker() as worker:
            res_os = worker.execute("import os")
            assert res_os.success is False
            assert res_os.error is not None
            assert "SandboxImportError" in res_os.error
            assert "os" in res_os.error
            assert "not authorized" in res_os.error

            res_dunder_os = worker.execute("__import__('os')")
            assert res_dunder_os.success is False
            assert res_dunder_os.error is not None
            assert "SandboxImportError" in res_dunder_os.error
            assert "os" in res_dunder_os.error
            assert "not authorized" in res_dunder_os.error

            res_subproc = worker.execute("from subprocess import run")
            assert res_subproc.success is False
            assert res_subproc.error is not None
            assert "SandboxImportError" in res_subproc.error
            assert "subprocess" in res_subproc.error
            assert "not authorized" in res_subproc.error

            res_math = worker.execute("import math\nprint(math.factorial(5))")
            assert res_math.success is True
            assert res_math.stdout.strip() == "120"

    def test_wildcard_patterns_allow_submodules(self) -> None:
        """Patterns like `collections.*` and `datetime.*` allow submodules."""
        with SandboxWorker() as worker:
            res = worker.execute(
                "import collections.abc\n"
                "from collections.abc import Iterable\n"
                "from datetime import date\n"
                "print(isinstance([1, 2], Iterable), date(2026, 1, 1).year)\n"
            )
            assert res.success is True
            assert res.stdout.strip() == "True 2026"

    def test_non_wildcard_pattern_blocks_submodules(self) -> None:
        """If only `urllib` is allowed without `urllib.*`, submodules fail."""
        config = SandboxConfig(authorized_imports=["urllib"])
        with SandboxWorker(config=config) as worker:
            res_sub = worker.execute("import urllib.request")
            assert res_sub.success is False
            assert res_sub.error is not None
            assert "urllib.request" in res_sub.error

            res_from_sub = worker.execute("from urllib import request")
            assert res_from_sub.success is False
            assert res_from_sub.error is not None
            assert "urllib.request" in res_from_sub.error

    def test_dynamic_runtime_dunder_import_blocked(self) -> None:
        """Concatenated string passed to `__import__` is caught at runtime."""
        with SandboxWorker() as worker:
            res = worker.execute(
                "mod_name = 'o' + 's'\n"
                "__import__(mod_name)\n"
            )
            assert res.success is False
            assert res.error is not None
            assert "SandboxImportError" in res.error
            assert "os" in res.error

    def test_importlib_and_imp_always_blocked(self) -> None:
        """`importlib` and `_imp` are blocked even if added to config."""
        config = SandboxConfig(
            authorized_imports=["importlib", "importlib.*", "_imp", "math"]
        )
        with SandboxWorker(config=config) as worker:
            for snippet in (
                "import importlib",
                "import importlib.util",
                "from importlib import import_module",
                "__import__('importlib')",
                "import _imp",
            ):
                res = worker.execute(snippet)
                assert res.success is False, f"Expected failure for: {snippet}"
                assert res.error is not None
                assert "SandboxImportError" in res.error

    def test_getattr_dunder_import_bypass_blocked(self) -> None:
        """Attempting to retrieve `__import__` via `getattr` is blocked."""
        with SandboxWorker() as worker:
            # Static literal getattr(..., '__import__') caught by AST
            res_static = worker.execute(
                "fn = getattr(__builtins__, '__import__')\n"
            )
            assert res_static.success is False
            assert res_static.error is not None
            assert "SandboxImportError" in res_static.error

            # Dynamic string getattr(..., '__imp' + 'ort__') caught at runtime
            res_dynamic = worker.execute(
                "import math\n"
                "key = '__imp' + 'ort__'\n"
                "fn = getattr(math, key)\n"
            )
            assert res_dynamic.success is False
            assert res_dynamic.error is not None
            assert "SandboxImportError" in res_dynamic.error

            # Direct attribute access `obj.__import__` caught by AST
            res_attr = worker.execute("__builtins__.__import__('os')")
            assert res_attr.success is False
            assert res_attr.error is not None
            assert "SandboxImportError" in res_attr.error

            # Normal getattr usage on user objects still works
            res_valid = worker.execute(
                "import math\n"
                "print(getattr(math, 'pi') > 3.14)\n"
            )
            assert res_valid.success is True
            assert res_valid.stdout.strip() == "True"

    def test_relative_imports_rejected(self) -> None:
        """Relative imports are rejected at both AST and __import__ level."""
        with pytest.raises(SandboxImportError):
            validate_imports_ast("from . import foo", ["math"])

        with SandboxWorker() as worker:
            res = worker.execute("__import__('math', level=1)")
            assert res.success is False
            assert res.error is not None
            assert "Relative imports are not authorized" in res.error

    def test_all_default_authorized_imports_work(self) -> None:
        """Every default module in SandboxConfig can be imported."""
        default_modules = [
            "math",
            "collections",
            "collections.abc",
            "itertools",
            "re",
            "json",
            "typing",
            "functools",
            "operator",
            "heapq",
            "bisect",
            "copy",
            "string",
            "random",
            "datetime",
            "array",
            "cmath",
        ]
        config = SandboxConfig()
        for mod in default_modules:
            assert is_module_authorized(mod, config.authorized_imports)

        with SandboxWorker(config=config) as worker:
            imports_code = "\n".join(
                f"import {mod}" for mod in default_modules
            )
            res = worker.execute(imports_code + "\nprint('ALL_OK')")
            assert res.success is True
            assert res.stdout.strip() == "ALL_OK"
