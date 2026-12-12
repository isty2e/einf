from collections.abc import Iterator
from dataclasses import dataclass, replace

from einf.axis import (
    Axis,
    AxisExpr,
    AxisPack,
    AxisTerms,
    ScalarAxisTermBase,
    ScalarAxisTerms,
)
from einf.diagnostics import ErrorCode, ValidationError
from einf.signature import Signature
from einf.solver import solve_dimensions
from einf.solver.api import resolve_dimensions
from einf.solver.equations import DimSolveResult
from einf.solver.search import DimensionAmbiguity
from einf.tensor_types import TensorLike


@dataclass(frozen=True, slots=True)
class PlanSelectionContext:
    """Shape-only candidate-selection context."""

    input_shapes: tuple[tuple[int, ...], ...]
    explicit_sizes: dict[str, int]


@dataclass(frozen=True, slots=True)
class RuntimeExecutionContext:
    """Canonical runtime context derived from one signature and input shapes."""

    axis_sizes: dict[str, int]
    pack_sizes: dict[str, tuple[int, ...]]
    lhs_terms: tuple[ScalarAxisTerms, ...]
    rhs_terms: tuple[ScalarAxisTerms, ...]
    pack_ranks: tuple[tuple[str, int], ...]

    @staticmethod
    def after_reduction(
        *,
        original_terms: AxisTerms,
        input_shapes: tuple[tuple[int, ...], ...],
        signature: Signature,
        explicit_sizes: dict[str, int],
    ) -> "RuntimeExecutionContext":
        """Resolve a unary consumer before reduction erases its axis boundaries.

        Parameters
        ----------
        original_terms : AxisTerms
            Input terms before the first reduction.
        input_shapes : tuple[tuple[int, ...], ...]
            Shape key of the original unary operation.
        signature : Signature
            Consumer signature, with surviving terms in their current order.
        explicit_sizes : dict[str, int]
            Size bindings of the enclosing operation.

        Returns
        -------
        RuntimeExecutionContext
            Expanded consumer terms with the original scalar and pack bindings.

        Raises
        ------
        ValidationError
            Required dimensions are ambiguous or inconsistent.
        ValueError
            The projection is not unary.
        """
        if len(input_shapes) != 1 or signature.input_arity != 1:
            raise ValueError("reduction projection requires a unary input")

        constraints = _reduction_constraints(
            original_terms, input_shapes[0], signature, explicit_sizes
        )
        terms, shape = next(constraints)
        while True:
            source = Signature(inputs=(terms,), outputs=signature.outputs)
            result = resolve_dimensions(
                source,
                input_shapes=(shape,),
                explicit_sizes=source.filter_explicit_sizes(explicit_sizes),
            )
            if not isinstance(result, DimensionAmbiguity):
                break

            additional = next(constraints, None)
            if additional is None:
                raise result.error()
            terms, shape = additional

        resolved = _context_from_bindings(source, result)
        surviving = expand_pack_terms(
            signature.inputs[0], resolved.pack_sizes, resolved.axis_sizes
        )
        return replace(resolved, lhs_terms=(surviving,))


def _reduction_constraints(
    terms: AxisTerms,
    shape: tuple[int, ...],
    consumer: Signature,
    explicit_sizes: dict[str, int],
) -> Iterator[tuple[AxisTerms, tuple[int, ...]]]:
    """Add linked constraints only if surviving terms cannot resolve the consumer."""
    if len(terms) != len(shape) or any(isinstance(term, AxisPack) for term in terms):
        # Even a removed term can determine where one pack ends and another starts.
        yield terms, shape
        return

    # The operation has checked feasibility. A discarded expression such as a+b
    # need not have a unique decomposition unless later axes depend on it.
    known = explicit_sizes.keys() | {
        term.name for term in terms if isinstance(term, Axis)
    }
    needed = consumer.axis_names() - known
    equations = {
        index: term.axis_names() - known
        for index, term in enumerate(terms)
        if isinstance(term, AxisExpr) and term not in consumer.inputs[0]
    }
    while True:
        yield (
            AxisTerms(
                tuple(term for i, term in enumerate(terms) if i not in equations)
            ),
            tuple(dim for i, dim in enumerate(shape) if i not in equations),
        )
        connected = [index for index, names in equations.items() if names & needed]
        if not connected:
            return
        for index in connected:
            needed.update(equations.pop(index))


def _pack_axis_name(pack_name: str, index: int) -> str:
    """Build stable synthetic scalar-axis name for one pack position."""
    return f"_einf_pack_{pack_name}_{index}"


def _validate_internal_pack_axis_collisions(
    *,
    axis_sizes: dict[str, int],
    pack_sizes: dict[str, tuple[int, ...]],
) -> None:
    """Reject user axis names that collide with internal synthetic pack names."""
    generated_names = {
        _pack_axis_name(pack_name, index)
        for pack_name, shape in pack_sizes.items()
        for index in range(len(shape))
    }
    collisions = tuple(sorted(set(axis_sizes) & generated_names))
    if collisions:
        raise ValidationError(
            code=ErrorCode.INCONSISTENT_DIMS,
            message=(
                "inconsistent dims: user axis names collide with internal pack expansion names"
            ),
            help="avoid axis names starting with '_einf_pack_'",
            related=("pack expansion",),
            data={"count": len(collisions)},
        )


def expand_pack_terms(
    axis_terms: AxisTerms,
    pack_sizes: dict[str, tuple[int, ...]],
    axis_sizes: dict[str, int],
) -> ScalarAxisTerms:
    """Expand pack terms to deterministic synthetic scalar axes."""
    expanded: list[ScalarAxisTermBase] = []
    for term in axis_terms:
        if isinstance(term, AxisPack):
            for index, dim in enumerate(pack_sizes[term.name]):
                name = _pack_axis_name(term.name, index)
                axis_sizes[name] = dim
                expanded.append(Axis(name))
            continue
        if isinstance(term, ScalarAxisTermBase):
            expanded.append(term)
            continue
        raise TypeError("unsupported axis term in pack expansion")
    return ScalarAxisTerms(tuple(expanded))


def build_runtime_execution_context(
    *,
    signature: Signature,
    tensors: tuple[TensorLike, ...],
    explicit_sizes: dict[str, int],
    input_shapes: tuple[tuple[int, ...], ...] | None = None,
) -> RuntimeExecutionContext:
    """Solve dimensions and normalize both signature sides to scalar-axis terms."""
    normalized_input_shapes = input_shapes
    if normalized_input_shapes is None:
        normalized_input_shapes = tuple(tensor.shape for tensor in tensors)

    solved = solve_dimensions(
        signature,
        input_shapes=normalized_input_shapes,
        explicit_sizes=explicit_sizes,
    )
    return _context_from_bindings(signature, solved)


def _context_from_bindings(
    signature: Signature, solved: DimSolveResult
) -> RuntimeExecutionContext:
    axis_sizes = dict(solved.axis_sizes)
    _validate_internal_pack_axis_collisions(
        axis_sizes=axis_sizes,
        pack_sizes=solved.pack_sizes,
    )

    lhs_terms = tuple(
        expand_pack_terms(axis_list, solved.pack_sizes, axis_sizes)
        for axis_list in signature.inputs
    )
    rhs_terms = tuple(
        expand_pack_terms(axis_list, solved.pack_sizes, axis_sizes)
        for axis_list in signature.outputs
    )
    pack_ranks = tuple(
        (pack_name, len(pack_shape))
        for pack_name, pack_shape in sorted(solved.pack_sizes.items())
    )
    return RuntimeExecutionContext(
        axis_sizes=axis_sizes,
        pack_sizes=dict(solved.pack_sizes),
        lhs_terms=lhs_terms,
        rhs_terms=rhs_terms,
        pack_ranks=pack_ranks,
    )


__all__ = [
    "PlanSelectionContext",
    "RuntimeExecutionContext",
    "build_runtime_execution_context",
    "expand_pack_terms",
]
