import os
import sys
from contextlib import contextmanager
from typing import Any, Iterable, Iterator, Sequence, Tuple

from src.agent_smith.sandbox.builtins_guard import (
    SandboxSecurityError,
    is_path_allowed,
)

# Events with a single path argument at `args[0]`
_SINGLE_PATH_EVENTS = frozenset(
    {
        "os.chdir",
        "os.chmod",
        "os.chown",
        "os.lchown",
        "os.listdir",
        "os.mkdir",
        "os.Posix_scandir",
        "os.remove",
        "os.rmdir",
        "os.scandir",
        "os.stat",
        "os.truncate",
        "os.unlink",
        "os.utime",
        "os.walk",
        "os.fwalk",
        "os.getxattr",
        "os.listxattr",
        "os.removexattr",
        "os.setxattr",
        "pathlib.Path.glob",
        "pathlib.Path.rglob",
        "glob.glob",
        "glob.glob/2",
        "shutil.rmtree",
        "shutil.chown",
    }
)

# Events with two path arguments at `args[0]` and `args[1]`
_DUAL_PATH_EVENTS = frozenset(
    {
        "os.link",
        "os.rename",
        "os.replace",
        "os.symlink",
        "shutil.copyfile",
        "shutil.copymode",
        "shutil.copystat",
        "shutil.copy",
        "shutil.copy2",
        "shutil.copytree",
        "shutil.move",
    }
)

# Process spawning / execution events via `os.*` that must always be denied
_FORBIDDEN_OS_PROCESS_EVENTS = frozenset(
    {
        "os.exec",
        "os.posix_spawn",
        "os.spawn",
        "os.system",
        "os.fork",
        "os.forkpty",
        "os.kill",
        "os.killpg",
        "os.putenv",
        "os.unsetenv",
    }
)


def _normalize_allowed_directories(
    allowed_directories: Iterable[str],
) -> Tuple[str, ...]:
    """Normalize `allowed_directories` using `os.path.realpath`."""
    normalized = []
    for raw_dir in allowed_directories:
        clean = raw_dir.strip()
        if clean:
            normalized.append(os.path.realpath(clean))
    return tuple(normalized)


def _ensure_path_authorized(
    target_path: Any,
    allowed_dirs: Sequence[str],
    event_name: str,
) -> None:
    """Validate `target_path` (normalizing symlinks and `..` via realpath)."""
    if not is_path_allowed(target_path, allowed_dirs):
        raise SandboxSecurityError(
            f"Filesystem access denied for event '{event_name}' on path "
            f"'{target_path}'. Allowed directories: {list(allowed_dirs)}"
        )


class FilesystemAuditGuard:
    """Process-level filesystem guard powered by `sys.addaudithook`.

    When active (`with guard.enforce():`), any `open` or `os.*` filesystem
    audit event targeting a path outside `allowed_directories` (after
    normalizing symlinks and `..` via `os.path.realpath`) is immediately
    rejected with `SandboxSecurityError`.

    While an authorized import is executing its loader (`with
    guard.allow_internal_import():`), read-only `open` events triggered by
    Python's standard `importlib._bootstrap_external` loader are permitted
    so authorized standard library modules can be loaded from disk.
    """

    def __init__(self, allowed_directories: Iterable[str]) -> None:
        self._allowed_dirs = _normalize_allowed_directories(
            allowed_directories
        )
        self._active: bool = False
        self._import_depth: int = 0
        self._installed: bool = False

    @property
    def allowed_directories(self) -> Tuple[str, ...]:
        """Return the tuple of `os.path.realpath`-normalized allowed dirs."""
        return self._allowed_dirs

    def install(self) -> None:
        """Register the audit hook with `sys.addaudithook` once."""
        if not self._installed:
            sys.addaudithook(self._audit_hook)
            self._installed = True

    @contextmanager
    def enforce(self) -> Iterator[None]:
        """Enable filesystem audit enforcement for the enclosed block."""
        prev = self._active
        self._active = True
        try:
            yield
        finally:
            self._active = prev

    @contextmanager
    def allow_internal_import(self) -> Iterator[None]:
        """Allow Python's module loader to read stdlib `.py`/`.so` files."""
        self._import_depth += 1
        try:
            yield
        finally:
            self._import_depth -= 1

    def _is_read_only_import_open(self, mode: Any, flags: Any) -> bool:
        """Return True if an `open` audit event is a read-only module load."""
        if self._import_depth <= 0:
            return False
        if isinstance(mode, str) and any(
            ch in mode for ch in ("w", "a", "x", "+")
        ):
            return False
        if isinstance(flags, int):
            write_mask = (
                os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
            )
            if flags & write_mask:
                return False
        return True

    def _audit_hook(self, event: str, args: Tuple[Any, ...]) -> None:
        if not self._active:
            return

        if event == "open":
            path = args[0] if len(args) > 0 else None
            mode = args[1] if len(args) > 1 else "r"
            flags = args[2] if len(args) > 2 else 0

            if self._is_read_only_import_open(mode, flags):
                return

            _ensure_path_authorized(path, self._allowed_dirs, event)
            return

        if event in _FORBIDDEN_OS_PROCESS_EVENTS:
            raise SandboxSecurityError(
                f"Process/system operation '{event}' is forbidden inside "
                "the sandbox."
            )

        if event in _SINGLE_PATH_EVENTS:
            if self._import_depth > 0 and event in {
                "os.stat",
                "os.listdir",
                "os.scandir",
                "os.Posix_scandir",
            }:
                return
            path = args[0] if len(args) > 0 else None
            _ensure_path_authorized(path, self._allowed_dirs, event)
            return

        if event in _DUAL_PATH_EVENTS:
            src_path = args[0] if len(args) > 0 else None
            dst_path = args[1] if len(args) > 1 else None
            _ensure_path_authorized(src_path, self._allowed_dirs, event)
            _ensure_path_authorized(dst_path, self._allowed_dirs, event)
            return

        if event == "tempfile.mkdtemp" or event == "tempfile.mkstemp":
            target = args[0] if len(args) > 0 else None
            _ensure_path_authorized(target, self._allowed_dirs, event)
            return

        if event.startswith("os."):
            # Fallback for any other `os.*` event carrying path arguments:
            # check every argument or fail closed if no path can be verified.
            checked_any = False
            for arg in args:
                if arg is None or isinstance(arg, bool):
                    continue
                if isinstance(arg, (str, bytes, os.PathLike)):
                    _ensure_path_authorized(arg, self._allowed_dirs, event)
                    checked_any = True
                elif isinstance(arg, int):
                    raise SandboxSecurityError(
                        f"File-descriptor operation '{event}' is denied "
                        "inside the sandbox."
                    )
            if not checked_any:
                raise SandboxSecurityError(
                    f"Operating system event '{event}' is denied inside "
                    "the sandbox."
                )
