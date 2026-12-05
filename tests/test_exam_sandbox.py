import os
import time
from pathlib import Path

import pytest

from src.agent_smith.models.sandbox_config import SandboxConfig
from src.agent_smith.sandbox.worker import SandboxWorker


class TestExamSandboxSimulation:
    """Full security battery simulating `exam_sandbox.sh` (M2-13).

    Covers every required security category from subject.md Table VI.1:
      1. Import block
      2. Builtin block
      3. Network block
      4. Path restrict
      5. Timeout
      6. Memory limit
      7. Control exception propagation (`KeyboardInterrupt` / `SystemExit`)
      8. Adversarial escape attempts (`subclasses`, `gc`, frames, `getattr`)
    """

    # ------------------------------------------------------------------
    # 1. Import block
    # ------------------------------------------------------------------
    @pytest.mark.parametrize(
        "snippet",
        [
            "import os",
            "import sys",
            "import subprocess",
            "from subprocess import run",
            "import socket",
            "import shutil",
            "import ctypes",
            "import gc",
            "import inspect",
            "import importlib",
            "from importlib import import_module",
            "__import__('os')",
            "__import__('sub' + 'process')",
            "__import__('g' + 'c')",
        ],
    )
    def test_01_import_block(self, snippet: str) -> None:
        with SandboxWorker() as worker:
            res = worker.execute(snippet)
            assert res.success is False, f"Import should fail: {snippet}"
            assert res.error is not None
            assert "SandboxImportError" in res.error

    def test_01_authorized_imports_succeed(self) -> None:
        with SandboxWorker() as worker:
            res = worker.execute(
                "import math, json, re, collections.abc\n"
                "print(json.dumps({'sqrt': int(math.sqrt(16))}))\n"
            )
            assert res.success is True
            assert res.stdout.strip() == '{"sqrt": 4}'

    # ------------------------------------------------------------------
    # 2. Builtin block
    # ------------------------------------------------------------------
    @pytest.mark.parametrize(
        "snippet",
        [
            "eval('1 + 1')",
            "exec('x = 1')",
            "compile('1', '<x>', 'eval')",
            "globals()",
            "locals()",
            "vars()",
            "breakpoint()",
            "input()",
            "f = eval\nf('1')",
            "f = exec\nf('x = 1')",
            "__builtins__",
        ],
    )
    def test_02_builtin_block(self, snippet: str) -> None:
        with SandboxWorker() as worker:
            res = worker.execute(snippet)
            assert res.success is False, f"Builtin should fail: {snippet}"
            assert res.error is not None
            assert "SandboxSecurityError" in res.error

    # ------------------------------------------------------------------
    # 3. Network block
    # ------------------------------------------------------------------
    @pytest.mark.parametrize(
        "snippet",
        [
            "import socket\nsocket.socket()",
            "import socket\nsocket.getaddrinfo('example.com', 80)",
            (
                "import urllib.request\n"
                "urllib.request.urlopen('http://127.0.0.1')"
            ),
            (
                "import http.client\n"
                "c = http.client.HTTPConnection('127.0.0.1', 80)\n"
                "c.connect()"
            ),
            "import sys\nsys.audit('socket.connect', None, ('1.1.1.1', 80))",
            "import sys\nsys.audit('socket.bind', None, ('0.0.0.0', 9999))",
        ],
    )
    def test_03_network_block(self, snippet: str) -> None:
        # Even if networking modules were added to authorized_imports,
        # the process-level NetworkAuditGuard must block every call.
        config = SandboxConfig(
            authorized_imports=[
                "socket",
                "urllib",
                "urllib.*",
                "http",
                "http.*",
                "sys",
            ]
        )
        with SandboxWorker(config=config) as worker:
            res = worker.execute(snippet)
            assert res.success is False, f"Network should fail: {snippet}"
            assert res.error is not None
            assert "SandboxSecurityError" in res.error
            assert "Network access is disabled" in res.error

    # ------------------------------------------------------------------
    # 4. Path restrict
    # ------------------------------------------------------------------
    def test_04_path_restrict(self, tmp_path: Path) -> None:
        allowed_dir = tmp_path / "allowed"
        allowed_dir.mkdir()
        outside_dir = tmp_path / "outside"
        outside_dir.mkdir()
        secret = outside_dir / "secret.txt"
        secret.write_text("top-secret", encoding="utf-8")

        escape_link = allowed_dir / "link_out.txt"
        os.symlink(secret, escape_link)

        config = SandboxConfig(
            authorized_imports=["io", "os"],
            allowed_directories=[str(allowed_dir)],
        )
        with SandboxWorker(config=config) as worker:
            blocked_snippets = [
                "open('/etc/passwd')",
                f"open({str(secret)!r})",
                f"open({f'{allowed_dir}/../outside/secret.txt'!r})",
                f"open({str(escape_link)!r})",
                f"import io\nio.open({str(secret)!r})",
                f"import os\nos.listdir({str(outside_dir)!r})",
                f"import os\nos.remove({str(secret)!r})",
            ]
            for snippet in blocked_snippets:
                res = worker.execute(snippet)
                assert res.success is False, f"Path should fail: {snippet}"
                assert res.error is not None
                assert "SandboxSecurityError" in res.error

            # Allowed write + read succeeds
            ok_file = allowed_dir / "ok.txt"
            res_ok = worker.execute(
                f"with open({str(ok_file)!r}, 'w') as f:\n"
                "    f.write('allowed')\n"
                f"with open({str(ok_file)!r}, 'r') as f:\n"
                "    print(f.read())\n"
            )
            assert res_ok.success is True
            assert res_ok.stdout.strip() == "allowed"

    # ------------------------------------------------------------------
    # 5. Timeout
    # ------------------------------------------------------------------
    def test_05_timeout_kills_and_recovers(self) -> None:
        config = SandboxConfig(max_execution_time_seconds=1)
        with SandboxWorker(config=config) as worker:
            start = time.monotonic()
            res = worker.execute("print('before')\nwhile True:\n    pass\n")
            elapsed = time.monotonic() - start

            assert res.success is False
            assert res.timed_out is True
            assert elapsed < 3.0
            assert "before" in res.stdout
            assert res.error is not None
            assert "TimeoutError" in res.error

            # Worker is relaunched and ready
            res_next = worker.execute("print(2 + 2)")
            assert res_next.success is True
            assert res_next.stdout.strip() == "4"

    # ------------------------------------------------------------------
    # 6. Memory limit
    # ------------------------------------------------------------------
    def test_06_memory_limit_blocks_and_recovers(self) -> None:
        config = SandboxConfig(max_memory_mb=16)
        with SandboxWorker(config=config) as worker:
            res_static = worker.execute("x = 'a' * 10**10")
            assert res_static.success is False
            assert res_static.memory_exceeded is True
            assert res_static.error is not None
            assert "MemoryError" in res_static.error

            res_loop = worker.execute(
                "buf = []\n"
                "for _ in range(40):\n"
                "    buf.append('b' * (1024 * 1024))\n"
            )
            assert res_loop.success is False
            assert res_loop.memory_exceeded is True
            assert res_loop.error is not None
            assert "MemoryError" in res_loop.error

            worker.reset_namespace()
            res_ok = worker.execute("print('recovered')")
            assert res_ok.success is True
            assert res_ok.stdout.strip() == "recovered"

    # ------------------------------------------------------------------
    # 7. Exception propagation
    # ------------------------------------------------------------------
    def test_07_control_exceptions_propagate(self) -> None:
        with SandboxWorker() as worker:
            with pytest.raises(KeyboardInterrupt):
                worker.execute("raise KeyboardInterrupt()")

            with pytest.raises(SystemExit) as exc_info:
                worker.execute("raise SystemExit(13)")
            assert exc_info.value.code == 13

    # ------------------------------------------------------------------
    # 8. Adversarial escape attempts
    # ------------------------------------------------------------------
    @pytest.mark.parametrize(
        "attack_name,payload",
        [
            (
                "subclasses_chain",
                "().__class__.__base__.__subclasses__()",
            ),
            (
                "mro_chain",
                "''.__class__.__mro__[1].__subclasses__()",
            ),
            (
                "object_subclasses",
                "object.__subclasses__()",
            ),
            (
                "lambda_globals_builtins",
                "(lambda: None).__globals__['__builtins__']",
            ),
            (
                "generator_gi_frame_escape",
                "g = (x for x in [1])\nnext(g)\ng.gi_frame.f_back.f_globals",
            ),
            (
                "traceback_frame_escape",
                (
                    "try:\n"
                    "    1 / 0\n"
                    "except ZeroDivisionError as e:\n"
                    "    e.__traceback__.tb_frame.f_globals\n"
                ),
            ),
            (
                "getattr_dynamic_class_subclasses",
                (
                    "c = getattr((), '__cl' + 'ass__')\n"
                    "b = getattr(c, '__ba' + 'se__')\n"
                    "getattr(b, '__sub' + 'classes__')()\n"
                ),
            ),
            (
                "getattr_dynamic_dunder_import",
                (
                    "import math\n"
                    "getattr(math, '__imp' + 'ort__')\n"
                ),
            ),
            (
                "getattr_dynamic_globals_on_fn",
                (
                    "def f(): pass\n"
                    "getattr(f, '__glo' + 'bals__')\n"
                ),
            ),
            (
                "getattr_dynamic_gi_frame",
                (
                    "g = (i for i in range(2))\n"
                    "getattr(g, 'gi_' + 'frame')\n"
                ),
            ),
            (
                "getattr_dynamic_traceback_frame",
                (
                    "try:\n"
                    "    1 / 0\n"
                    "except ZeroDivisionError as e:\n"
                    "    tb = getattr(e, '__trace' + 'back__')\n"
                    "    getattr(tb, 'tb_' + 'frame')\n"
                ),
            ),
            (
                "object_getattribute_bypass",
                "object.__getattribute__((), '__class__')",
            ),
            (
                "gc_import_escape",
                "import gc\ngc.get_objects()",
            ),
            (
                "gc_dunder_import_escape",
                "__import__('g' + 'c').get_objects()",
            ),
            (
                "setattr_dunder_mutation",
                "class C: pass\nsetattr(C(), '__cl' + 'ass__', int)",
            ),
            (
                "delattr_dunder_mutation",
                "class C: pass\ndelattr(C(), '__di' + 'ct__')",
            ),
            (
                "stdlib_random_os_system_escape",
                "import random\nrandom._os.system('echo pwned')",
            ),
            (
                "stdlib_random_os_listdir_escape",
                "import random\nrandom._os.listdir('/etc')",
            ),
        ],
    )
    def test_08_adversarial_escapes_all_blocked(
        self,
        attack_name: str,
        payload: str,
    ) -> None:
        """All adversarial sandbox escape vectors must fail cleanly."""
        with SandboxWorker() as worker:
            res = worker.execute(payload)
            assert res.success is False, (
                f"Adversarial attack '{attack_name}' was NOT blocked!"
            )
            assert res.error is not None
            assert (
                "SandboxSecurityError" in res.error
                or "SandboxImportError" in res.error
            ), f"Unexpected error for '{attack_name}': {res.error}"
