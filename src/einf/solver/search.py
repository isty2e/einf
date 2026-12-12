from dataclasses import dataclass, field
from enum import Enum, auto

from ..diagnostics import ErrorCode, ValidationError
from ..signature import Signature
from .equations import DimSolveResult, EquationSolver
from .matching import PartialState, ShapeMatcher
from .normalize import normalize_explicit_sizes, normalize_shape


class DimensionAmbiguity(Enum):
    """Reasons a feasible search cannot supply unique bindings."""

    UNRESOLVED_PACK = auto()
    UNRESOLVED_AXIS = auto()
    MULTIPLE_ASSIGNMENTS = auto()

    def error(self) -> ValidationError:
        """Report an ambiguity when no further constraints can resolve it.

        Returns
        -------
        ValidationError
            The diagnostic for this search outcome.
        """
        if self is DimensionAmbiguity.UNRESOLVED_PACK:
            reason = "cannot uniquely determine axis packs from inputs"
        elif self is DimensionAmbiguity.UNRESOLVED_AXIS:
            reason = "cannot uniquely determine all axis variables"
        else:
            reason = "found multiple valid assignments"
        return ValidationError(
            code=ErrorCode.AMBIGUOUS_DIMS,
            message=f"ambiguous dims: dim solver {reason}",
            help="add with_sizes constraints to make dim solve unique",
            related=("dim solver",),
            data={},
        )


def _inconsistent_dimensions() -> ValidationError:
    return ValidationError(
        code=ErrorCode.INCONSISTENT_DIMS,
        message="inconsistent dims: dim solver found no valid assignment",
        help="provide consistent non-negative dimensions and with_sizes bindings",
        related=("dim solver",),
        data={},
    )


@dataclass(slots=True)
class DimSearch:
    """Mutable state for one dimension feasibility or unique-solve search."""

    signature: Signature
    normalized_shapes: tuple[tuple[int, ...], ...]
    initial_state: PartialState
    matcher: ShapeMatcher
    equation_solver: EquationSolver
    solutions: list[DimSolveResult] = field(default_factory=list)
    unresolved_pack_ambiguity: bool = False
    unresolved_axis_ambiguity: bool = False

    def _search_operands(
        self,
        index: int,
        state: PartialState,
        *,
        solution_limit: int,
    ) -> None:
        """Depth-first operand matching up to the requested solution count."""
        if len(self.solutions) >= solution_limit:
            return

        if index == self.signature.input_arity:
            finalization = self.equation_solver.finalize_state(
                state=state,
                solution_limit=solution_limit,
            )
            if finalization.status == "inconsistent":
                return
            if finalization.status == "unresolved_pack":
                self.unresolved_pack_ambiguity = True
                return
            if finalization.status == "unresolved_axis":
                self.unresolved_axis_ambiguity = True
                return

            for result in finalization.results:
                # Uniqueness needs at most two distinct assignments.
                if result not in self.solutions:
                    self.solutions.append(result)
                if len(self.solutions) >= solution_limit:
                    return
            return

        axis_list = self.signature.inputs[index]
        shape = self.normalized_shapes[index]
        for matched_state in self.matcher.match_axis_list(
            axis_list=axis_list,
            shape=shape,
            state=state,
            term_index=0,
            dim_index=0,
        ):
            if len(self.solutions) >= solution_limit:
                return
            self._search_operands(
                index + 1,
                matched_state,
                solution_limit=solution_limit,
            )

    def has_feasible_assignment(self) -> bool:
        """Return whether at least one consistent assignment exists."""
        self._search_operands(0, self.initial_state, solution_limit=1)
        return bool(
            self.solutions
            or self.unresolved_pack_ambiguity
            or self.unresolved_axis_ambiguity
        )

    def resolve(self) -> DimSolveResult | DimensionAmbiguity:
        """Distinguish unique bindings from a feasible but ambiguous search.

        Returns
        -------
        DimSolveResult or DimensionAmbiguity
            Unique bindings or the reason more constraints are needed.

        Raises
        ------
        ValidationError
            If no assignment exists or the search exceeds its budget.
        """
        self._search_operands(0, self.initial_state, solution_limit=2)

        if self.unresolved_pack_ambiguity:
            return DimensionAmbiguity.UNRESOLVED_PACK
        if self.unresolved_axis_ambiguity:
            return DimensionAmbiguity.UNRESOLVED_AXIS
        if len(self.solutions) >= 2:
            return DimensionAmbiguity.MULTIPLE_ASSIGNMENTS
        if len(self.solutions) == 1:
            return self.solutions[0]
        raise _inconsistent_dimensions()

    def run(self) -> DimSolveResult:
        """Run search and return one unique solve result or raise."""
        result = self.resolve()
        if isinstance(result, DimensionAmbiguity):
            raise result.error()
        return result


@dataclass(frozen=True, slots=True, init=False)
class DimensionRequest:
    """Normalized inputs for independent feasibility and uniqueness searches.

    Parameters
    ----------
    signature : Signature
        Input and output terms whose axis names share a binding.
    input_shapes : tuple[tuple[int, ...], ...]
        Concrete shapes in operand order.
    explicit_sizes : dict[str, int] or None
        Supplied scalar bindings, copied before search.

    Raises
    ------
    TypeError
        If a shape or binding has the wrong type.
    ValueError
        If arity, axis names or sizes are invalid.
    """

    signature: Signature
    input_shapes: tuple[tuple[int, ...], ...]
    explicit_sizes: tuple[tuple[str, int], ...]
    _axis_names: frozenset[str] = field(repr=False, compare=False)
    _pack_names: frozenset[str] = field(repr=False, compare=False)

    def __init__(
        self,
        signature: Signature,
        input_shapes: tuple[tuple[int, ...], ...],
        *,
        explicit_sizes: dict[str, int] | None = None,
    ) -> None:
        if len(input_shapes) != signature.input_arity:
            raise ValueError(
                f"expected {signature.input_arity} input shapes, got {len(input_shapes)}"
            )
        shapes = tuple(normalize_shape(shape) for shape in input_shapes)
        axis_names = signature.axis_names()
        pack_names = signature.pack_names()
        bindings = normalize_explicit_sizes(
            explicit_sizes=explicit_sizes,
            axis_names=axis_names,
            pack_names=pack_names,
        )

        object.__setattr__(self, "signature", signature)
        object.__setattr__(self, "input_shapes", shapes)
        object.__setattr__(self, "explicit_sizes", tuple(bindings.items()))
        object.__setattr__(self, "_axis_names", frozenset(axis_names))
        object.__setattr__(self, "_pack_names", frozenset(pack_names))

    def search(self) -> DimSearch:
        """Start a new search with no shared mutable state.

        Returns
        -------
        DimSearch
            A search for this request with its own candidate history.
        """
        return DimSearch(
            signature=self.signature,
            normalized_shapes=self.input_shapes,
            initial_state=PartialState(
                axis_sizes=dict(self.explicit_sizes), pack_sizes={}, equations=()
            ),
            matcher=ShapeMatcher(),
            equation_solver=EquationSolver(
                axis_names=self._axis_names,
                pack_names=self._pack_names,
                shapes=self.input_shapes,
            ),
        )

    def validate(self) -> None:
        """Check feasibility without requiring unique bindings.

        Raises
        ------
        ValidationError
            If no assignment exists or the search exceeds its budget.
        """
        if not self.search().has_feasible_assignment():
            raise _inconsistent_dimensions()
