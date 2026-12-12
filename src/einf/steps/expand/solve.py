from functools import lru_cache

from einf.axis import AxisTerms, ScalarAxisTerms
from einf.signature import Signature
from einf.solver import solve_dimensions

from .compile import compile_bound_expand
from .model import ExpandSymbolicProgram


@lru_cache(maxsize=1_024)
def _repeat_solver_signature(lhs_terms: AxisTerms, rhs_terms: AxisTerms) -> Signature:
    """Build cached unary signature for expand shape solving."""
    return Signature(inputs=(lhs_terms,), outputs=(rhs_terms,))


def solve_expand_program_from_input_shape(
    *,
    input_shape: tuple[int, ...],
    lhs_terms: AxisTerms,
    rhs_terms: AxisTerms,
    explicit_sizes: dict[str, int],
) -> tuple[ExpandSymbolicProgram, tuple[int, ...]] | None:
    """Solve unary expand from one input shape and build executable program."""
    signature = _repeat_solver_signature(lhs_terms, rhs_terms)
    solved = solve_dimensions(
        signature,
        input_shapes=(input_shape,),
        explicit_sizes=explicit_sizes,
    )

    try:
        scalar_lhs = ScalarAxisTerms.from_spec(lhs_terms)
        scalar_rhs = ScalarAxisTerms.from_spec(rhs_terms)
    except TypeError:
        return None

    return compile_bound_expand(scalar_lhs, scalar_rhs, solved.axis_sizes)


__all__ = [
    "solve_expand_program_from_input_shape",
]
