"""Centralized immutable constants for Agent Smith."""

from typing import Any, Final, Literal, NoReturn


class _ImmutableConstantsMeta(type):
    """Metaclass that prevents modifying or deleting class constants."""

    def __setattr__(cls, name: str, value: Any) -> NoReturn:
        raise AttributeError(
            f"Cannot modify constant '{cls.__name__}.{name}': "
            "constants are immutable."
        )

    def __delattr__(cls, name: str) -> NoReturn:
        raise AttributeError(
            f"Cannot delete constant '{cls.__name__}.{name}': "
            "constants are immutable."
        )


class Constants(metaclass=_ImmutableConstantsMeta):
    """Read-only namespace holding project-wide constants."""

    def __init__(self) -> None:
        raise TypeError("Constants class cannot be instantiated.")

    # =========================================================================
    # Paths & File Utilities
    # =========================================================================
    MODELS_PATH: Final[str] = "configs/llm_models.json"
    SANDBOX_CONFIG_FALLBACK_DIR: Final[str] = "configs"
    JSON_EXT: Final[str] = ".json"
    DEFAULT_JSON_INDENT: Final[int] = 2
    ALLOWED_OUTPUT_EXTS: Final[tuple[str, ...]] = (
        ".json",
        ".txt",
        ".md",
        ".log",
        ".py",
        ".diff",
        ".patch",
    )

    # =========================================================================
    # Logging
    # =========================================================================
    LOG_FORMAT: Final[str] = (
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    LOG_DATE_FORMAT: Final[str] = "%H:%M:%S"

    # =========================================================================
    # LLM / Prompts
    # =========================================================================
    SYSTEM_PROMPT: Final[str] = (
        """You are an assistan the fix issues writting Python code..

Answer ALWAYS following this SPECIFIC format:

Thought: What you are going to do
Code:
```````````python
your code here
``````````<end_code>
Observation: The return of code execution

Example:

Thought: I am going to calculate the result of multiplying 3 times 4.
Code:
`````````python
print(3 * 4)
````````<end_code>
Observation: 12

Thought: The result is 12, I have the answer.
Code:
```````python
final_answer(12)
``````<end_code>
"""
    )

    # =========================================================================
    # Sandbox: Configuration Defaults & Limits
    # =========================================================================
    DEFAULT_AUTHORIZED_IMPORTS: Final[tuple[str, ...]] = (
        "math",
        "math.*",
        "collections",
        "collections.*",
        "itertools",
        "re",
        "json",
        "typing",
        "typing.*",
        "functools",
        "operator",
        "heapq",
        "bisect",
        "copy",
        "string",
        "random",
        "datetime",
        "datetime.*",
        "array",
        "cmath",
    )
    DEFAULT_ALLOWED_DIRECTORIES: Final[tuple[str, ...]] = (
        "/testbed",
        "/tmp/agent",
    )
    DEFAULT_MAX_EXECUTION_TIME_SECONDS: Final[int] = 30
    DEFAULT_MAX_MEMORY_MB: Final[int] = 512
    DEFAULT_MAX_OUTPUT_CHARS: Final[int] = 10_000

    # =========================================================================
    # Sandbox: Worker & REPL
    # =========================================================================
    FINAL_ANSWER_NAME: Final[str] = "final_answer"
    SANDBOX_FILENAME: Final[str] = "<sandbox>"
    SANDBOX_NAMESPACE_NAME: Final[str] = "__sandbox__"
    WORKER_MP_START_METHOD: Final[Literal["spawn"]] = "spawn"
    WORKER_JOIN_TIMEOUT_SECONDS: Final[float] = 1.0
    REPL_EXIT_COMMANDS: Final[frozenset[str]] = frozenset(
        {"exit", "exit()", "quit", "quit()"}
    )
    REPL_PROMPT: Final[str] = "sandbox>>> "
    REPL_CONTINUATION_PROMPT: Final[str] = "... "

    # =========================================================================
    # Sandbox: Builtins & Attribute Security Policies
    # =========================================================================
    # Built-in functions removed or blocked from the sandbox namespace (§V.2.3)
    FORBIDDEN_BUILTINS: Final[frozenset[str]] = frozenset(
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

    # Dangerous dunder and frame/generator introspection attributes blocked in
    # AST and runtime `getattr` / `setattr` / `delattr` to prevent escapes.
    FORBIDDEN_ATTRIBUTES: Final[frozenset[str]] = frozenset(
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

    DYNAMIC_ATTR_BUILTINS: Final[frozenset[str]] = frozenset(
        {"getattr", "setattr", "delattr", "hasattr"}
    )

    # =========================================================================
    # Sandbox: Import Security Policies
    # =========================================================================
    # Modules that must never be imported even if a wildcard pattern were
    # misconfigured.
    ALWAYS_FORBIDDEN_MODULES: Final[frozenset[str]] = frozenset(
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

    LOADER_BLOCKED_MODULES: Final[frozenset[str]] = frozenset(
        {"importlib", "_imp", "imp", "builtins", "__builtin__"}
    )

    # Attributes that cannot be retrieved dynamically via `getattr(obj, name)`
    # to prevent bypassing `__import__` or accessing module loaders/builtins.
    FORBIDDEN_DUNDER_ATTRS: Final[frozenset[str]] = frozenset(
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

    RESTRICTED_IMPORT_ATTRS: Final[frozenset[str]] = frozenset(
        {"__import__", "__loader__", "__spec__"}
    )

    RESTRICTED_GETATTR_MODULES: Final[frozenset[str]] = frozenset(
        {"builtins", "__builtin__", "importlib", "_imp", "sys", "os"}
    )

    # =========================================================================
    # Sandbox: Filesystem Audit Events
    # =========================================================================
    # Events with a single path argument at `args[0]`
    SINGLE_PATH_AUDIT_EVENTS: Final[frozenset[str]] = frozenset(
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
    DUAL_PATH_AUDIT_EVENTS: Final[frozenset[str]] = frozenset(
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
    FORBIDDEN_OS_PROCESS_EVENTS: Final[frozenset[str]] = frozenset(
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

    IMPORT_ALLOWED_FS_EVENTS: Final[frozenset[str]] = frozenset(
        {"os.stat", "os.listdir", "os.scandir", "os.Posix_scandir"}
    )

    WRITE_OPEN_MODES: Final[tuple[str, ...]] = ("w", "a", "x", "+")

    # =========================================================================
    # Sandbox: Network Audit Events
    # =========================================================================
    # Prefix families of CPython audit events associated with networking.
    NETWORK_EVENT_PREFIXES: Final[tuple[str, ...]] = (
        "socket.",
        "urllib.",
        "http.",
        "ftplib.",
        "smtplib.",
        "poplib.",
        "imaplib.",
        "telnetlib.",
        "nntplib.",
    )

    # Explicit socket/HTTP audit events emitted by CPython stdlib modules.
    EXPLICIT_NETWORK_EVENTS: Final[frozenset[str]] = frozenset(
        {
            "socket.__new__",
            "socket.bind",
            "socket.connect",
            "socket.connect_ex",
            "socket.getaddrinfo",
            "socket.gethostbyaddr",
            "socket.gethostbyname",
            "socket.gethostbyname_ex",
            "socket.gethostname",
            "socket.getnameinfo",
            "socket.getservbyname",
            "socket.getservbyport",
            "socket.sendmsg",
            "socket.sendto",
            "socket.sethostname",
            "urllib.Request",
            "http.client.connect",
            "http.client.send",
        }
    )

    # =========================================================================
    # Sandbox: Memory Guard Limits & Heuristics
    # =========================================================================
    BYTES_PER_MB: Final[int] = 1024 * 1024
    STATIC_INT_MAX_EXP: Final[int] = 10_000
    STATIC_INT_MAX_BASE: Final[int] = 10**9
    STATIC_INT_MAX_LSHIFT: Final[int] = 64
    CPYTHON_PTR_SIZE_BYTES: Final[int] = 8
    MEMORY_ALLOC_BUILTINS: Final[frozenset[str]] = frozenset(
        {"bytes", "bytearray"}
    )
    # Bitmask for checking traced memory every 16 executed lines (step & 15)
    MEMORY_TRACE_CHECK_INTERVAL_MASK: Final[int] = 15
