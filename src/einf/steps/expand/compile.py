from collections.abc import Callable
from functools import lru_cache

from einf.axis import (
    Axis,
    AxisInt,
    AxisTerms,
    ScalarAxisTerms,
    term_size,
)
from einf.shape import (
    compile_fast_shape_eval_fn,
    compile_shape_eval_fn,
    compile_shape_node,
)

from .model import ExpandCompiledProgram, ExpandSymbolicProgram


@lru_cache(maxsize=2_048)
def build_expand_symbolic_program(
    lhs_terms: AxisTerms,
    rhs_terms: AxisTerms,
) -> ExpandSymbolicProgram:
    """Build one expand program from canonical unary axis terms."""
    compiled = _compile_expand_program(
        lhs_terms=lhs_terms,
        rhs_terms=rhs_terms,
    )
    return ExpandSymbolicProgram(
        lhs_terms=lhs_terms,
        rhs_terms=rhs_terms,
        compiled=compiled,
    )


def compile_bound_expand(
    lhs_terms: ScalarAxisTerms,
    rhs_terms: ScalarAxisTerms,
    axis_sizes: dict[str, int],
) -> tuple[ExpandSymbolicProgram, tuple[int, ...]] | None:
    """Compile solved extents without treating equal-sized axes as interchangeable.

    Parameters
    ----------
    lhs_terms : ScalarAxisTerms
        Physical input axes in the order consumed by expand.
    rhs_terms : ScalarAxisTerms
        Requested output axes, including inserted dimensions.
    axis_sizes : dict[str, int]
        Scalar sizes established by the dimension solver.

    Returns
    -------
    tuple[ExpandSymbolicProgram, tuple[int, ...]] or None
        Executable expand and output shape, or None for unresolved terms.
    """
    mapping = _build_output_to_input(lhs_terms=lhs_terms, rhs_terms=rhs_terms)
    try:
        input_shape = tuple(term_size(term, axis_sizes) for term in iter(lhs_terms))
        target_shape = tuple(term_size(term, axis_sizes) for term in iter(rhs_terms))
    except KeyError:
        return None
    if any(dim < 0 for dim in (*input_shape, *target_shape)):
        return None

    bound_lhs = AxisTerms.from_spec(input_shape)
    bound_rhs = AxisTerms.from_spec(target_shape)
    if mapping is None:
        # Different expressions can still match by value after solving.
        program = build_expand_symbolic_program(bound_lhs, bound_rhs)
    else:
        program = ExpandSymbolicProgram(
            lhs_terms=bound_lhs,
            rhs_terms=bound_rhs,
            compiled=_compile_expand_program(
                lhs_terms=bound_lhs, rhs_terms=bound_rhs, output_to_input_value=mapping
            ),
        )
    if program.compiled is None:
        return None
    return program, target_shape


def _compile_expand_program(
    *,
    lhs_terms: AxisTerms,
    rhs_terms: AxisTerms,
    output_to_input_value: tuple[int | None, ...] | None = None,
) -> ExpandCompiledProgram | None:
    try:
        scalar_lhs_terms = ScalarAxisTerms.from_spec(lhs_terms)
        scalar_rhs_terms = ScalarAxisTerms.from_spec(rhs_terms)
    except TypeError:
        return None

    if not scalar_lhs_terms.is_shape_bindable():
        return None

    if output_to_input_value is None:
        output_to_input_value = _build_output_to_input(
            lhs_terms=scalar_lhs_terms,
            rhs_terms=scalar_rhs_terms,
        )
    if output_to_input_value is None:
        return None

    permutation = tuple(
        input_index for input_index in output_to_input_value if input_index is not None
    )
    identity_permutation = tuple(range(len(permutation)))
    insert_axes = tuple(
        output_index
        for output_index, mapped_input in enumerate(output_to_input_value)
        if mapped_input is None
    )

    lhs_axis_names: list[str | None] = []
    lhs_literal_dims: list[int | None] = []
    axis_index_by_name: dict[str, int] = {}
    lhs_axis_equal_checks: list[tuple[int, int]] = []
    for lhs_index, lhs_term in enumerate(scalar_lhs_terms):
        if isinstance(lhs_term, Axis):
            lhs_axis_names.append(lhs_term.name)
            lhs_literal_dims.append(None)
            known_lhs_index = axis_index_by_name.get(lhs_term.name)
            if known_lhs_index is None:
                axis_index_by_name[lhs_term.name] = lhs_index
            else:
                lhs_axis_equal_checks.append((known_lhs_index, lhs_index))
            continue
        if isinstance(lhs_term, AxisInt):
            lhs_axis_names.append(None)
            lhs_literal_dims.append(lhs_term.value)
            continue
        return None

    rhs_shape_eval_fns: list[
        Callable[[tuple[int, ...], dict[str, int]], int | None]
    ] = []
    rhs_fast_shape_eval_fns: list[Callable[[tuple[int, ...], dict[str, int]], int]] = []
    has_fast_shape_eval = True
    for rhs_term in iter(scalar_rhs_terms):
        shape_node = compile_shape_node(
            term=rhs_term,
            axis_index_by_name=axis_index_by_name,
        )
        if shape_node is None:
            return None
        rhs_shape_eval_fns.append(compile_shape_eval_fn(shape_node))
        fast_shape_eval_fn = compile_fast_shape_eval_fn(shape_node)
        if fast_shape_eval_fn is None:
            has_fast_shape_eval = False
        else:
            rhs_fast_shape_eval_fns.append(fast_shape_eval_fn)

    axis_names: set[str] = set()
    for lhs_term in scalar_lhs_terms:
        axis_names.update(lhs_term.axis_names())
    for rhs_term in scalar_rhs_terms:
        axis_names.update(rhs_term.axis_names())

    return ExpandCompiledProgram(
        lhs_axis_names=tuple(lhs_axis_names),
        lhs_literal_dims=tuple(lhs_literal_dims),
        lhs_axis_equal_checks=tuple(lhs_axis_equal_checks),
        rhs_shape_eval_fns=tuple(rhs_shape_eval_fns),
        rhs_fast_shape_eval_fns=(
            tuple(rhs_fast_shape_eval_fns) if has_fast_shape_eval else None
        ),
        output_to_input=output_to_input_value,
        insert_axes=insert_axes,
        permutation=permutation,
        has_non_identity_permutation=permutation != identity_permutation,
        axis_names=frozenset(axis_names),
    )


def _build_output_to_input(
    *,
    lhs_terms: ScalarAxisTerms,
    rhs_terms: ScalarAxisTerms,
) -> tuple[int | None, ...] | None:
    """Build rhs-position to lhs-axis mapping for unary expand lowering."""
    lhs_tokens = tuple(lhs_term.stable_token() for lhs_term in lhs_terms)
    remaining_lhs = list(range(len(lhs_tokens)))
    output_to_input: list[int | None] = []

    for rhs_term in rhs_terms:
        mapped_input: int | None = None
        rhs_token = rhs_term.stable_token()
        for remaining_index, lhs_index in enumerate(remaining_lhs):
            if lhs_tokens[lhs_index] != rhs_token:
                continue
            mapped_input = lhs_index
            del remaining_lhs[remaining_index]
            break
        output_to_input.append(mapped_input)

    if remaining_lhs:
        return None
    return tuple(output_to_input)


__all__ = [
    "build_expand_symbolic_program",
    "compile_bound_expand",
]
