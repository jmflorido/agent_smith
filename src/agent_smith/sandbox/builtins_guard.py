import ast
import builtins
import os
from typing import Any, Callable, Dict, Iterable, Optional, Sequence

from src.agent_smith.sandbox.imports_guard import (
    make_safe_getattr,
    make_safe_import,
)

_REAL_OPEN = builtins.open
_REAL_SETATTR = builtins.setattr
_REAL_DELATTR = builtins.delattr

# Built-in functions removed or blocked from the sandbox namespace (§V.2.3).
FORBIDDEN_BUILTINS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "globals",
        "locals",
        "vars",
        "breakpoint",
        "input",
        "help",
        "memoryview",
        "quit",
        "exit",
        "copyright",
        "credits",
        "license",
    }
)

# Dangerous dunder and frame/generator introspection attributes blocked in AST
# and runtime `getattr` / `setattr` / `delattr` to prevent sandbox escapes
# such as `().__class__.__base__.__subclasses__()`.
FORBIDDEN_ATTRIBUTES = frozenset(
    {
        "__subclasses__",
        "__globals__",
        "__builtins__",
        "__code__",
        "__closure__",
        "__mro__",
        "__bases__",
        "__base__",
        "__class__",
        "__dict__",
        "__import__",
        "__loader__",
        "__spec__",
        "__qualname__",
        "__self__",
        "__func__",
        "__wrapped__",
        "__init_subclass__",
        "__set_name__",
        "__delattr__",
        "__setattr__",
        "__getattribute__",
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_await",
        "ag_frame",
        "ag_code",
        "f_back",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_code",
        "__traceback__",
        "tb_frame",
        "tb_next",
    }
)


class SandboxSecurityError(PermissionError):
    """Raised when sandboxed code uses a forbidden builtin or attribute."""


def _make_blocked_builtin(name: str) -> Callable[..., Any]:
    """Return a stub function that raises SandboxSecurityError when called."""

    def _blocked(*_args: Any, **_kwargs: Any) -> Any:
        raise SandboxSecurityError(
            f"Built-in function '{name}()' is disabled in the sandbox "
            "for security reasons."
        )

    _blocked.__name__ = name
    _blocked.__qualname__ = name
    return _blocked


def is_path_allowed(
    target_path: Any,
    allowed_directories: Iterable[str],
) -> bool:
    """Return True if `target_path` resolves inside `allowed_directories`."""
    if isinstance(target_path, int):
        # Raw file descriptors cannot be validated safely as paths
        return False
    try:
        path_str = os.fspath(target_path)
    except TypeError:
        return False
    if isinstance(path_str, bytes):
        try:
            path_str = path_str.decode("utf-8")
        except UnicodeDecodeError:
            return False

    real_target = os.path.realpath(path_str)
    for raw_dir in allowed_directories:
        clean_dir = raw_dir.strip()
        if not clean_dir:
            continue
        real_allowed = os.path.realpath(clean_dir)
        try:
            common = os.path.commonpath([real_target, real_allowed])
        except ValueError:
            continue
        if common == real_allowed:
            return True
    return False


def make_restricted_open(
    allowed_directories: Sequence[str],
) -> Callable[..., Any]:
    """Return a replacement `open()` restricted to `allowed_directories`."""
    dirs = tuple(allowed_directories)

    def _restricted_open(
        file: Any,
        mode: str = "r",
        buffering: int = -1,
        encoding: Any = None,
        errors: Any = None,
        newline: Any = None,
        closefd: bool = True,
        opener: Any = None,
    ) -> Any:
        if opener is not None or not closefd or isinstance(file, int):
            raise SandboxSecurityError(
                "Low-level file descriptor or custom opener access in open() "
                "is blocked by the sandbox."
            )
        if not is_path_allowed(file, dirs):
            raise SandboxSecurityError(
                f"File access to '{file}' is denied. Allowed directories: "
                f"{list(dirs)}"
            )
        return _REAL_OPEN(
            file,
            mode=mode,
            buffering=buffering,
            encoding=encoding,
            errors=errors,
            newline=newline,
            closefd=True,
            opener=None,
        )

    return _restricted_open


def make_safe_setattr() -> Callable[[Any, str, Any], None]:
    """Build a replacement `setattr` blocking dangerous dunder attributes."""

    def _safe_setattr(obj: Any, name: str, value: Any) -> None:
        if not isinstance(name, str):
            raise TypeError("setattr(): attribute name must be string")
        if name in FORBIDDEN_ATTRIBUTES or name.startswith("__"):
            raise SandboxSecurityError(
                f"Modifying attribute '{name}' via setattr() is blocked "
                "by the sandbox security policy."
            )
        _REAL_SETATTR(obj, name, value)

    return _safe_setattr


def make_safe_delattr() -> Callable[[Any, str], None]:
    """Build a replacement `delattr` blocking dangerous dunder attributes."""

    def _safe_delattr(obj: Any, name: str) -> None:
        if not isinstance(name, str):
            raise TypeError("delattr(): attribute name must be string")
        if name in FORBIDDEN_ATTRIBUTES or name.startswith("__"):
            raise SandboxSecurityError(
                f"Deleting attribute '{name}' via delattr() is blocked "
                "by the sandbox security policy."
            )
        _REAL_DELATTR(obj, name)

    return _safe_delattr


def build_restricted_builtins(
    authorized_imports: Sequence[str],
    allowed_directories: Sequence[str],
    import_context_factory: Optional[Callable[[], Any]] = None,
) -> Dict[str, Any]:
    """Construct the restricted `__builtins__` mapping for the sandbox.

    - Removes/blocks `eval`, `exec`, `compile`, `globals`, `locals`, `vars`,
      `breakpoint`, `input`, and interactive helpers.
    - Replaces `__import__` with `make_safe_import(authorized_imports)`.
    - Replaces `open` with `make_restricted_open(allowed_directories)` so
      unrestricted `open` is never available.
    - Replaces `getattr`, `setattr`, and `delattr` with guarded versions.
    """
    safe_builtins: Dict[str, Any] = {}
    for name, val in builtins.__dict__.items():
        if name in FORBIDDEN_BUILTINS:
            continue
        safe_builtins[name] = val

    # Provide explicit stubs for forbidden callables so calling them raises
    # a clear SandboxSecurityError explaining that the builtin is disabled,
    # while keeping them absent from raw builtins inspection.
    for blocked_name in FORBIDDEN_BUILTINS:
        safe_builtins[blocked_name] = _make_blocked_builtin(blocked_name)

    safe_builtins["__import__"] = make_safe_import(
        authorized_imports,
        import_context_factory=import_context_factory,
    )
    safe_builtins["open"] = make_restricted_open(allowed_directories)
    safe_builtins["getattr"] = make_safe_getattr(
        extra_forbidden_attrs=FORBIDDEN_ATTRIBUTES
    )
    safe_builtins["setattr"] = make_safe_setattr()
    safe_builtins["delattr"] = make_safe_delattr()
    return safe_builtins


class _BuiltinAndAttributeASTValidator(ast.NodeVisitor):
    """AST visitor rejecting forbidden builtins and dangerous attributes."""

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in FORBIDDEN_ATTRIBUTES:
            raise SandboxSecurityError(
                f"Access to restricted attribute '{node.attr}' is blocked "
                "by the sandbox security policy."
            )
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == "__builtins__":
            raise SandboxSecurityError(
                "Direct access to '__builtins__' is blocked by the sandbox "
                "security policy."
            )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name):
            fn_name = node.func.id
            if fn_name in FORBIDDEN_BUILTINS:
                raise SandboxSecurityError(
                    f"Calling forbidden built-in '{fn_name}()' is blocked "
                    "by the sandbox security policy."
                )
            if fn_name in {"getattr", "setattr", "delattr", "hasattr"}:
                if len(node.args) >= 2:
                    attr_arg = node.args[1]
                    if isinstance(attr_arg, ast.Constant) and isinstance(
                        attr_arg.value, str
                    ):
                        if attr_arg.value in FORBIDDEN_ATTRIBUTES:
                            raise SandboxSecurityError(
                                f"Accessing restricted attribute "
                                f"'{attr_arg.value}' via {fn_name}() is "
                                "blocked by the sandbox security policy."
                            )
        self.generic_visit(node)


def validate_builtins_and_attributes_ast(tree: ast.AST) -> None:
    """Validate an AST against forbidden builtins and dangerous attributes.

    Raises:
        SandboxSecurityError: If any forbidden builtin call or dangerous
            dunder/frame attribute is present in `tree`.
    """
    validator = _BuiltinAndAttributeASTValidator()
    validator.visit(tree)
