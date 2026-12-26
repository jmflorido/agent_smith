import ast
import sys
import tracemalloc
from contextlib import contextmanager
from types import FrameType
from typing import Any, Callable, Iterator, Optional

from utils.constants import Constants

try:
    import resource as _resource
except ImportError:  # pragma: no cover
    _resource = None  # type: ignore[assignment]


def apply_process_memory_rlimit(max_memory_mb: int) -> bool:
    """Apply `resource.setrlimit(RLIMIT_AS, ...)` to the current child process.

    On Linux, `RLIMIT_AS` caps the virtual address space of the process so the
    OS kernel immediately fails allocations exceeding `max_memory_mb` with
    `MemoryError` (or terminates the child if stack allocation fails).
    On macOS/Darwin, the kernel may reject `setrlimit(RLIMIT_AS, ...)` with
    `ValueError` or `OSError`; in that case this function returns `False` and
    `MemoryLimitGuard` enforces the memory budget via AST pre-checks and
    `tracemalloc` monitoring.
    """
    if _resource is None or max_memory_mb <= 0:
        return False

    limit_bytes = int(max_memory_mb) * Constants.BYTES_PER_MB
    rlimit_as = getattr(_resource, "RLIMIT_AS", None)
    if rlimit_as is None:
        return False

    try:
        _, hard = _resource.getrlimit(rlimit_as)
        new_hard = (
            limit_bytes
            if hard == _resource.RLIM_INFINITY or hard > limit_bytes
            else hard
        )
        new_soft = min(limit_bytes, new_hard)
        _resource.setrlimit(rlimit_as, (new_soft, new_hard))
        return True
    except (ValueError, OSError):
        try:
            _, hard = _resource.getrlimit(rlimit_as)
            _resource.setrlimit(rlimit_as, (limit_bytes, hard))
            return True
        except (ValueError, OSError):
            return False


def format_memory_limit_error(
    max_memory_mb: int,
    detail: Optional[str] = None,
    worker_restarted: bool = False,
) -> str:
    """Format a clear, standardized MemoryError message for the LLM."""
    base = (
        f"MemoryError: Execution exceeded the maximum allowed memory limit "
        f"of {max_memory_mb} MB."
    )
    if detail:
        base = f"{base} ({detail})"
    if worker_restarted:
        base = (
            f"{base} The sandbox worker process was terminated and "
            "relaunched; all previously defined variables and in-memory "
            "state were lost."
        )
    return base


def _eval_static_int_expr(
    node: ast.AST,
    max_exp: int = Constants.STATIC_INT_MAX_EXP,
) -> Optional[int]:
    """Safely evaluate constant int expressions like `10**10` or `2 << 30`."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        if not isinstance(node.value, bool):
            return int(node.value)
        return None

    if isinstance(node, ast.UnaryOp):
        operand = _eval_static_int_expr(node.operand, max_exp=max_exp)
        if operand is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        return None

    if isinstance(node, ast.BinOp):
        left = _eval_static_int_expr(node.left, max_exp=max_exp)
        right = _eval_static_int_expr(node.right, max_exp=max_exp)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.FloorDiv) and right != 0:
            return left // right
        if isinstance(node.op, ast.Pow):
            if (
                0 <= right <= max_exp
                and abs(left) <= Constants.STATIC_INT_MAX_BASE
            ):
                return int(left**right)
            return None
        if isinstance(node.op, ast.LShift):
            if 0 <= right <= Constants.STATIC_INT_MAX_LSHIFT:
                return left << right
            return None
    return None


def _estimate_static_seq_unit_bytes(node: ast.AST) -> Optional[int]:
    """Return estimated bytes per repeat unit for a constant literal."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (str, bytes)):
            return max(1, len(node.value))
    if isinstance(node, (ast.List, ast.Tuple)):
        # In 64-bit CPython, each list/tuple slot holds an 8-byte PyObject*
        return max(1, len(node.elts)) * Constants.CPYTHON_PTR_SIZE_BYTES
    return None


class _MemoryASTValidator(ast.NodeVisitor):
    """AST visitor catching static huge allocations (e.g. `'a' * 10**10`).

    Even on operating systems where `RLIMIT_AS` is not enforced by the kernel
    (such as macOS), this prevents a single C-level string/list/bytes/range
    allocation from exhausting host swap before Python returns to bytecode.
    """

    def __init__(self, max_memory_mb: int) -> None:
        self._max_memory_mb = max_memory_mb
        self._limit_bytes = int(max_memory_mb) * Constants.BYTES_PER_MB

    def visit_BinOp(self, node: ast.BinOp) -> None:
        # Check sequence repetition: `'a' * (10**10)` or `(10**10) * [0]`
        if isinstance(node.op, ast.Mult):
            unit_left = _estimate_static_seq_unit_bytes(node.left)
            count_right = _eval_static_int_expr(node.right)
            if unit_left is not None and count_right is not None:
                if unit_left * count_right > self._limit_bytes:
                    est_mb = (
                        unit_left * count_right
                    ) // Constants.BYTES_PER_MB
                    raise MemoryError(
                        f"Requested sequence allocation (~{est_mb} MB) "
                        f"exceeds sandbox limit of {self._max_memory_mb} MB."
                    )

            unit_right = _estimate_static_seq_unit_bytes(node.right)
            count_left = _eval_static_int_expr(node.left)
            if unit_right is not None and count_left is not None:
                if unit_right * count_left > self._limit_bytes:
                    est_mb = (
                        unit_right * count_left
                    ) // Constants.BYTES_PER_MB
                    raise MemoryError(
                        f"Requested sequence allocation (~{est_mb} MB) "
                        f"exceeds sandbox limit of {self._max_memory_mb} MB."
                    )

        # Check huge integer exponentiation: e.g. `10 ** (10**8)`
        if isinstance(node.op, ast.Pow):
            base = _eval_static_int_expr(node.left)
            exp = _eval_static_int_expr(node.right)
            if base is not None and exp is not None and abs(base) >= 2:
                # Approximate bit length: exp * (abs(base).bit_length() - 1)
                approx_bytes = (exp * max(1, abs(base).bit_length() - 1)) // 8
                if approx_bytes > self._limit_bytes:
                    raise MemoryError(
                        f"Requested integer exponentiation exceeds sandbox "
                        f"memory limit of {self._max_memory_mb} MB."
                    )

        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        # Check `bytearray(10**10)` or `bytes(10**10)`
        if (
            isinstance(node.func, ast.Name)
            and node.func.id in Constants.MEMORY_ALLOC_BUILTINS
        ):
            if len(node.args) == 1:
                size = _eval_static_int_expr(node.args[0])
                if size is not None and size > self._limit_bytes:
                    raise MemoryError(
                        f"Requested {node.func.id} allocation ("
                        f"{size // Constants.BYTES_PER_MB} MB) exceeds "
                        f"sandbox limit of {self._max_memory_mb} MB."
                    )
        self.generic_visit(node)


def validate_memory_ast(tree: ast.AST, max_memory_mb: int) -> None:
    """Validate an AST against static allocations exceeding `max_memory_mb`."""
    validator = _MemoryASTValidator(max_memory_mb)
    validator.visit(tree)


class MemoryLimitGuard:
    """Enforces `max_memory_mb` inside the sandbox child process.

    Combines:
    1. OS-level `resource.setrlimit(RLIMIT_AS)` when supported by the kernel.
    2. Static AST pre-validation for huge single-op literals (`'a' * 10**10`).
    3. Runtime `tracemalloc` + lightweight line trace hook so incremental
       allocations inside loops raise `MemoryError` as soon as the tracked
       heap exceeds `max_memory_mb` (ensuring portability across Linux and
       macOS).
    """

    def __init__(self, max_memory_mb: int) -> None:
        self.max_memory_mb = max_memory_mb
        self.limit_bytes = int(max_memory_mb) * Constants.BYTES_PER_MB
        self.rlimit_applied: bool = False

    def install(self) -> None:
        """Apply `resource.setrlimit(RLIMIT_AS)` and start `tracemalloc`."""
        self.rlimit_applied = apply_process_memory_rlimit(self.max_memory_mb)
        if not tracemalloc.is_tracing():
            tracemalloc.start()

    def check_current_memory(self) -> None:
        """Raise `MemoryError` if current/peak tracked memory exceeds limit."""
        if not tracemalloc.is_tracing():
            return
        current, _ = tracemalloc.get_traced_memory()
        if current > self.limit_bytes:
            raise MemoryError(
                f"Allocated memory ({current // Constants.BYTES_PER_MB} MB) "
                f"exceeded sandbox limit of {self.max_memory_mb} MB."
            )

    @contextmanager
    def enforce(self) -> Iterator[None]:
        """Monitor memory allocations during code execution."""
        if not tracemalloc.is_tracing():
            tracemalloc.start()

        step_counter = 0

        def _trace_fn(
            frame: FrameType,
            event: str,
            _arg: Any,
        ) -> Optional[Callable[..., Any]]:
            nonlocal step_counter
            if event == "line":
                step_counter += 1
                # Check every 16 lines to keep trace overhead negligible
                if (
                    step_counter & Constants.MEMORY_TRACE_CHECK_INTERVAL_MASK
                ) == 0:
                    current, _ = tracemalloc.get_traced_memory()
                    if current > self.limit_bytes:
                        raise MemoryError(
                            f"Allocated memory "
                            f"({current // Constants.BYTES_PER_MB} MB) "
                            f"exceeded sandbox limit of "
                            f"{self.max_memory_mb} MB."
                        )
            return _trace_fn

        prev_trace = sys.gettrace()
        sys.settrace(_trace_fn)
        try:
            yield
            self.check_current_memory()
        finally:
            sys.settrace(prev_trace)
