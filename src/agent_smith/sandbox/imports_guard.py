import ast
import builtins
from fnmatch import fnmatchcase
from types import ModuleType
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

_REAL_IMPORT = builtins.__import__
_REAL_GETATTR = builtins.getattr

# Modules that must never be imported even if a wildcard pattern were
# misconfigured, because they allow sandbox escape or arbitrary dynamic import.
_ALWAYS_FORBIDDEN_MODULES = frozenset(
    {
        "builtins",
        "__builtin__",
        "importlib",
        "_imp",
        "imp",
        "sys",
        "os",
        "posix",
        "nt",
        "subprocess",
        "ctypes",
        "_ctypes",
        "socket",
        "_socket",
        "shutil",
        "pty",
        "fcntl",
        "resource",
        "signal",
        "gc",
        "inspect",
    }
)

# Attributes that cannot be retrieved dynamically via `getattr(obj, name)`
# to prevent bypassing `__import__` or accessing module loaders/builtins.
_FORBIDDEN_DUNDER_ATTRS = frozenset(
    {
        "__import__",
        "__builtins__",
        "__globals__",
        "__code__",
        "__closure__",
        "__loader__",
        "__spec__",
        "__subclasses__",
        "__bases__",
        "__mro__",
    }
)


class SandboxImportError(ImportError):
    """Raised when sandboxed code attempts an unauthorized import."""


def is_module_authorized(
    module_name: str,
    authorized_patterns: Iterable[str],
) -> bool:
    """Return True if `module_name` matches the configured import allowlist.

    Rules:
    - Relative or empty module names are rejected.
    - `"importlib"` and `"importlib.*"` are always blocked unless explicitly
      handled, and dangerous internal loader modules (`_imp`, `builtins`) are
      never allowed.
    - An exact pattern like `"math"` matches `"math"`.
    - A wildcard pattern like `"collections.*"` matches `"collections"` and any
      submodule such as `"collections.abc"`.
    """
    cleaned = module_name.strip()
    if not cleaned or cleaned.startswith("."):
        return False

    top_level = cleaned.split(".", 1)[0]
    if top_level in {"importlib", "_imp", "imp", "builtins", "__builtin__"}:
        return False

    for raw_pattern in authorized_patterns:
        pattern = raw_pattern.strip()
        if not pattern:
            continue
        if pattern == cleaned:
            return True
        if pattern.endswith(".*"):
            prefix = pattern[:-2]
            if cleaned == prefix or cleaned.startswith(f"{prefix}."):
                return True
        elif "*" in pattern and fnmatchcase(cleaned, pattern):
            return True

    return False


def _raise_unauthorized_import(
    module_name: str,
    authorized_patterns: Sequence[str],
) -> None:
    allowed_preview = ", ".join(sorted(set(authorized_patterns)))
    raise SandboxImportError(
        f"Import of module '{module_name}' is not authorized by the sandbox "
        f"allowlist. Authorized patterns: [{allowed_preview}]"
    )


class _ImportASTValidator(ast.NodeVisitor):
    """AST visitor that validates all `import` and `from ... import ...` nodes.

    Also inspects static calls to `__import__(...)` and `getattr(..., ...)`
    targeting `__import__` or `__builtins__`.
    """

    def __init__(self, authorized_patterns: Sequence[str]) -> None:
        self._patterns = list(authorized_patterns)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if not is_module_authorized(alias.name, self._patterns):
                _raise_unauthorized_import(alias.name, self._patterns)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level and node.level > 0:
            raise SandboxImportError(
                "Relative imports are not authorized inside the sandbox."
            )
        if not node.module:
            raise SandboxImportError(
                "Empty module in 'from ... import' is not authorized."
            )

        if not is_module_authorized(node.module, self._patterns):
            _raise_unauthorized_import(node.module, self._patterns)

        # Also check if `from pkg import submodule` points to an unauthorized
        # dotted path when wildcard patterns are used.
        for alias in node.names:
            if alias.name == "*":
                continue
            candidate_sub = f"{node.module}.{alias.name}"
            if candidate_sub.split(".", 1)[0] in _ALWAYS_FORBIDDEN_MODULES:
                _raise_unauthorized_import(candidate_sub, self._patterns)

        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in {"__import__", "__loader__", "__spec__"}:
            raise SandboxImportError(
                f"Access to attribute '{node.attr}' is blocked by the sandbox "
                "import policy."
            )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        # Check literal calls to `__import__("...")` at AST level
        if isinstance(node.func, ast.Name) and node.func.id == "__import__":
            if not node.args:
                raise SandboxImportError(
                    "Calling '__import__' without arguments is not allowed."
                )
            first_arg = node.args[0]
            if isinstance(first_arg, ast.Constant) and isinstance(
                first_arg.value, str
            ):
                if not is_module_authorized(first_arg.value, self._patterns):
                    _raise_unauthorized_import(first_arg.value, self._patterns)

        # Check literal calls to `getattr(obj, "__import__")` at AST level
        if isinstance(node.func, ast.Name) and node.func.id == "getattr":
            if len(node.args) >= 2:
                second_arg = node.args[1]
                if isinstance(second_arg, ast.Constant) and isinstance(
                    second_arg.value, str
                ):
                    if second_arg.value in _FORBIDDEN_DUNDER_ATTRS:
                        raise SandboxImportError(
                            f"Accessing '{second_arg.value}' via getattr() "
                            "is blocked by the sandbox import policy."
                        )

        self.generic_visit(node)


def validate_imports_ast(
    code: str,
    authorized_patterns: Sequence[str],
) -> ast.Module:
    """Parse `code` into an AST and validate all imports against allowlist.

    Raises:
        SyntaxError: If `code` is not valid Python syntax.
        SandboxImportError: If any `import`, `from ... import`, or attribute
            access violates the configured `authorized_patterns`.
    """
    tree = ast.parse(code, filename="<sandbox>", mode="exec")
    validator = _ImportASTValidator(authorized_patterns)
    validator.visit(tree)
    return tree


def make_safe_import(
    authorized_patterns: Sequence[str],
    import_context_factory: Optional[Callable[[], Any]] = None,
) -> Callable[..., ModuleType]:
    """Build a replacement `__import__` function enforcing the allowlist."""
    patterns = tuple(authorized_patterns)

    def _load_real(name: str, fromlist: Sequence[str]) -> ModuleType:
        if import_context_factory is not None:
            with import_context_factory():
                return _REAL_IMPORT(name, {}, {}, fromlist, 0)
        return _REAL_IMPORT(name, {}, {}, fromlist, 0)

    def _safe_import(
        name: str,
        globals: Optional[Mapping[str, Any]] = None,
        locals: Optional[Mapping[str, Any]] = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> ModuleType:
        if not isinstance(name, str):
            raise SandboxImportError("Module name must be a string.")
        if level != 0:
            raise SandboxImportError(
                "Relative imports are not authorized inside the sandbox."
            )
        if not is_module_authorized(name, patterns):
            _raise_unauthorized_import(name, patterns)

        if fromlist:
            for item in fromlist:
                if not isinstance(item, str) or item == "*":
                    continue
                candidate = f"{name}.{item}"
                # If a pattern explicitly blocks submodules (e.g. only "math"
                # is allowed without "math.*"), importing an attribute like
                # `from math import sqrt` is allowed, unless `candidate` is
                # itself an unauthorized submodule import attempt on a package
                # that is not authorized via `pkg.*`.
                top_mod = _load_real(name, ())
                attr_val = getattr(top_mod, item, None)
                if isinstance(attr_val, ModuleType):
                    if not is_module_authorized(candidate, patterns):
                        _raise_unauthorized_import(candidate, patterns)

        # Call real import with empty globals/locals so internal relative
        # imports inside standard library modules (e.g. `datetime` importing
        # `time` or `_strptime` in C/Python) continue to work seamlessly.
        module = _load_real(name, fromlist)

        # If `from pkg import submod` triggered loading a submodule, verify it
        if fromlist:
            for item in fromlist:
                if not isinstance(item, str) or item == "*":
                    continue
                sub_val = getattr(module, item, None)
                if isinstance(sub_val, ModuleType):
                    sub_name = getattr(sub_val, "__name__", f"{name}.{item}")
                    if not is_module_authorized(sub_name, patterns):
                        _raise_unauthorized_import(sub_name, patterns)

        return module

    return _safe_import


def make_safe_getattr(
    extra_forbidden_attrs: Optional[Iterable[str]] = None,
) -> Callable[..., Any]:
    """Build a replacement `getattr` blocking `__import__` and internals."""
    forbidden = set(_FORBIDDEN_DUNDER_ATTRS)
    if extra_forbidden_attrs is not None:
        forbidden.update(extra_forbidden_attrs)

    def _safe_getattr(obj: Any, name: str, *default: Any) -> Any:
        if not isinstance(name, str):
            raise TypeError("getattr(): attribute name must be string")
        if name in forbidden:
            raise SandboxImportError(
                f"Accessing '{name}' via getattr() is blocked by the "
                "sandbox security policy."
            )
        if isinstance(obj, ModuleType) and obj.__name__ in {
            "builtins",
            "__builtin__",
            "importlib",
            "_imp",
            "sys",
            "os",
        }:
            raise SandboxImportError(
                f"Inspecting restricted module '{obj.__name__}' via "
                "getattr() is not allowed."
            )
        if len(default) > 1:
            raise TypeError(
                f"getattr expected at most 3 arguments, got {2 + len(default)}"
            )
        return _REAL_GETATTR(obj, name, *default)

    return _safe_getattr
