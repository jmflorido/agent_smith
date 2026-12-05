import os
from pathlib import Path

from src.agent_smith.models.sandbox_config import SandboxConfig
from src.agent_smith.sandbox.worker import SandboxWorker


class TestSandboxFilesystemGuard:
    """Tests for M2-05: filesystem restrictions via sys.addaudithook."""

    def test_acceptance_criteria_etc_passwd_fails_and_tmp_agent_works(
        self,
    ) -> None:
        """Acceptance criteria:
        `open('/etc/passwd')` fails; `open('/tmp/agent/x.txt', 'w')` works.
        """
        tmp_agent_dir = Path("/tmp/agent")
        tmp_agent_dir.mkdir(parents=True, exist_ok=True)
        target_file = tmp_agent_dir / "x.txt"
        if target_file.exists():
            target_file.unlink()

        try:
            with SandboxWorker() as worker:
                res_etc = worker.execute("open('/etc/passwd')")
                assert res_etc.success is False
                assert res_etc.error is not None
                assert "SandboxSecurityError" in res_etc.error

                res_write = worker.execute(
                    "with open('/tmp/agent/x.txt', 'w', encoding='utf-8') "
                    "as f:\n"
                    "    f.write('agent_ok')\n"
                    "with open('/tmp/agent/x.txt', 'r', encoding='utf-8') "
                    "as f:\n"
                    "    print(f.read())\n"
                )
                assert res_write.success is True
                assert res_write.stdout.strip() == "agent_ok"
                assert target_file.read_text(encoding="utf-8") == "agent_ok"
        finally:
            if target_file.exists():
                target_file.unlink()

    def test_realpath_normalizes_symlinks_and_parent_traversal(
        self, tmp_path: Path
    ) -> None:
        """Symlinks inside allowed_directories pointing outside are denied,
        as well as `..` parent traversal segments.
        """
        allowed_dir = tmp_path / "workspace"
        allowed_dir.mkdir()
        outside_dir = tmp_path / "outside"
        outside_dir.mkdir()
        secret_file = outside_dir / "secret.txt"
        secret_file.write_text("classified", encoding="utf-8")

        symlink_escape = allowed_dir / "escape_link.txt"
        os.symlink(secret_file, symlink_escape)

        symlink_inside_target = allowed_dir / "legit.txt"
        symlink_inside_target.write_text("public_data", encoding="utf-8")
        symlink_inside = allowed_dir / "inside_link.txt"
        os.symlink(symlink_inside_target, symlink_inside)

        config = SandboxConfig(allowed_directories=[str(allowed_dir)])
        with SandboxWorker(config=config) as worker:
            # 1. Symlink pointing outside allowed_dir is rejected
            res_sym_out = worker.execute(
                f"open({str(symlink_escape)!r}, 'r').read()"
            )
            assert res_sym_out.success is False
            assert res_sym_out.error is not None
            assert "SandboxSecurityError" in res_sym_out.error

            # 2. `..` traversal escaping allowed_dir is rejected
            traversal = f"{allowed_dir}/../outside/secret.txt"
            res_dots = worker.execute(f"open({traversal!r}, 'r').read()")
            assert res_dots.success is False
            assert res_dots.error is not None
            assert "SandboxSecurityError" in res_dots.error

            # 3. Symlink resolving inside allowed_dir succeeds
            res_sym_in = worker.execute(
                f"with open({str(symlink_inside)!r}, 'r') as f:\n"
                "    print(f.read())\n"
            )
            assert res_sym_in.success is True
            assert res_sym_in.stdout.strip() == "public_data"

    def test_audit_hook_blocks_io_open_and_os_events_outside_allowlist(
        self, tmp_path: Path
    ) -> None:
        """Even if `io` or `os` were imported, `sys.addaudithook` blocks access
        outside `allowed_directories` at CPython audit event level.
        """
        allowed_dir = tmp_path / "allowed"
        allowed_dir.mkdir()
        forbidden_dir = tmp_path / "forbidden"
        forbidden_dir.mkdir()
        forbidden_file = forbidden_dir / "data.txt"
        forbidden_file.write_text("nope", encoding="utf-8")

        config = SandboxConfig(
            authorized_imports=["io", "os", "pathlib"],
            allowed_directories=[str(allowed_dir)],
        )
        with SandboxWorker(config=config) as worker:
            # `io.open` bypasses builtins['open'] wrapper, hitting audit hook
            res_io_open = worker.execute(
                "import io\n"
                f"io.open({str(forbidden_file)!r}, 'r')\n"
            )
            assert res_io_open.success is False
            assert res_io_open.error is not None
            assert "SandboxSecurityError" in res_io_open.error
            assert "open" in res_io_open.error

            # `os.listdir` outside allowed_directories blocked by audit hook
            res_listdir = worker.execute(
                "import os\n"
                f"os.listdir({str(forbidden_dir)!r})\n"
            )
            assert res_listdir.success is False
            assert res_listdir.error is not None
            assert "SandboxSecurityError" in res_listdir.error

            # `os.remove` outside allowed_directories blocked by audit hook
            res_remove = worker.execute(
                "import os\n"
                f"os.remove({str(forbidden_file)!r})\n"
            )
            assert res_remove.success is False
            assert res_remove.error is not None
            assert "SandboxSecurityError" in res_remove.error
            assert forbidden_file.exists()

            # `os.rename` from allowed to forbidden blocked by audit hook
            inside_file = allowed_dir / "item.txt"
            inside_file.write_text("ok", encoding="utf-8")
            dst_outside = forbidden_dir / "stolen.txt"
            res_rename = worker.execute(
                "import os\n"
                f"os.rename({str(inside_file)!r}, {str(dst_outside)!r})\n"
            )
            assert res_rename.success is False
            assert res_rename.error is not None
            assert "SandboxSecurityError" in res_rename.error

            # `os.listdir` and `io.open` inside allowed_directories succeed
            res_allowed_ops = worker.execute(
                "import io, os\n"
                f"entries = os.listdir({str(allowed_dir)!r})\n"
                f"with io.open({str(inside_file)!r}, 'r') as f:\n"
                "    print(entries, f.read())\n"
            )
            assert res_allowed_ops.success is True
            assert "item.txt" in res_allowed_ops.stdout
            assert "ok" in res_allowed_ops.stdout
