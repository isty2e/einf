from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock

from ..signature import Signature
from .equations import DimSolveResult
from .search import DimensionAmbiguity, DimensionRequest

_SOLVE_CACHE_MAX_ENTRIES = 4_096


@dataclass(frozen=True, slots=True)
class _SolveCacheKey:
    """Structural cache key for one canonical dim-solver invocation."""

    signature: Signature
    input_shapes: tuple[tuple[int, ...], ...]
    explicit_sizes: tuple[tuple[str, int], ...]

    @classmethod
    def from_request(cls, request: DimensionRequest, /) -> "_SolveCacheKey":
        return cls(
            request.signature,
            request.input_shapes,
            tuple(sorted(request.explicit_sizes)),
        )


class _SolveCache:
    """Thread-safe bounded LRU cache for `solve_dimensions`."""

    def __init__(self, *, max_entries: int) -> None:
        self._max_entries = max_entries
        self._entries: OrderedDict[_SolveCacheKey, DimSolveResult] = OrderedDict()
        self._lock = RLock()

    def get(self, key: _SolveCacheKey) -> DimSolveResult | None:
        """Return a defensive copy of one cached solve result."""
        with self._lock:
            cached = self._entries.get(key)
            if cached is None:
                return None

            self._entries.move_to_end(key)
            return _clone_solve_result(cached)

    def contains(self, key: _SolveCacheKey) -> bool:
        """Return whether one unique solve result is cached without cloning it."""
        with self._lock:
            if key not in self._entries:
                return False
            self._entries.move_to_end(key)
            return True

    def put(self, *, key: _SolveCacheKey, result: DimSolveResult) -> None:
        """Insert one solve result into cache with LRU eviction."""
        cloned = _clone_solve_result(result)
        with self._lock:
            self._entries[key] = cloned
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)


def _clone_solve_result(result: DimSolveResult) -> DimSolveResult:
    """Clone mutable mappings in one dim-solve result."""
    return DimSolveResult(
        axis_sizes=dict(result.axis_sizes),
        pack_sizes=dict(result.pack_sizes),
    )


_SOLVE_CACHE = _SolveCache(max_entries=_SOLVE_CACHE_MAX_ENTRIES)


def validate_dimensions(
    signature: Signature,
    input_shapes: tuple[tuple[int, ...], ...],
    *,
    explicit_sizes: dict[str, int] | None = None,
) -> None:
    """Validate that at least one dimension assignment is consistent.

    Unlike `solve_dimensions`, this accepts ambiguous assignments when execution
    does not require their concrete values.

    Parameters
    ----------
    signature : Signature
        Transform signature to validate.
    input_shapes : tuple[tuple[int, ...], ...]
        Concrete input tensor shapes in input-arity order.
    explicit_sizes : dict[str, int] or None
        Optional pre-bound scalar axis sizes, equivalent to `.with_sizes(...)`.

    Raises
    ------
    ValidationError
        If no consistent assignment exists or search exceeds its work limit.
    ValueError
        If input contracts are malformed.
    TypeError
        If argument types are invalid.
    """
    request = DimensionRequest(signature, input_shapes, explicit_sizes=explicit_sizes)
    if not _SOLVE_CACHE.contains(_SolveCacheKey.from_request(request)):
        request.validate()


def resolve_dimensions(
    signature: Signature,
    input_shapes: tuple[tuple[int, ...], ...],
    *,
    explicit_sizes: dict[str, int] | None = None,
) -> DimSolveResult | DimensionAmbiguity:
    """Resolve an eager request that may still admit additional constraints.

    Parameters
    ----------
    signature : Signature
        Transform signature to solve.
    input_shapes : tuple[tuple[int, ...], ...]
        Concrete shapes in operand order.
    explicit_sizes : dict[str, int] or None
        Pre-bound scalar axis sizes.

    Returns
    -------
    DimSolveResult or DimensionAmbiguity
        Independent bindings or the reason they are not unique. Only unique
        bindings enter the cache.

    Raises
    ------
    ValidationError
        If no assignment exists or the search exceeds its budget.
    ValueError
        If arity, axis names or sizes are invalid.
    TypeError
        If a shape or binding has the wrong type.
    """
    request = DimensionRequest(signature, input_shapes, explicit_sizes=explicit_sizes)
    key = _SolveCacheKey.from_request(request)
    cached = _SOLVE_CACHE.get(key)
    if cached is not None:
        return cached

    result = request.search().resolve()
    if isinstance(result, DimSolveResult):
        _SOLVE_CACHE.put(key=key, result=result)
    return result


def solve_dimensions(
    signature: Signature,
    input_shapes: tuple[tuple[int, ...], ...],
    *,
    explicit_sizes: dict[str, int] | None = None,
) -> DimSolveResult:
    """Solve symbolic axis variables and packs for concrete input shapes.

    Parameters
    ----------
    signature : Signature
        Transform signature to solve.
    input_shapes : tuple[tuple[int, ...], ...]
        Concrete input tensor shapes in input-arity order.
    explicit_sizes : dict[str, int] or None
        Optional pre-bound scalar axis sizes, equivalent to `.with_sizes(...)`.

    Returns
    -------
    DimSolveResult
        Unique resolved scalar and pack assignments.

    Raises
    ------
    ValidationError
        If the assignment is missing or ambiguous, or search exceeds its work limit.
    ValueError
        If input contracts are malformed.
    TypeError
        If argument types are invalid.
    """
    result = resolve_dimensions(signature, input_shapes, explicit_sizes=explicit_sizes)
    if isinstance(result, DimensionAmbiguity):
        raise result.error()
    return result


__all__ = [
    "solve_dimensions",
    "validate_dimensions",
]
