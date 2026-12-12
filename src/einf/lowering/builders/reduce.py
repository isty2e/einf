from einf.axis import Axis, AxisExpr, AxisSide, AxisTerms
from einf.axis.matching import resolve_axis_permutation
from einf.ir import IRProgram, LoweringSignature
from einf.plans.symbolic import SymbolicPlan
from einf.reduction.schema import ReducerName, ReducerPhase, ReducerPlan
from einf.signature import Signature
from einf.steps.base import SymbolicStep
from einf.steps.permute import (
    AxisPermuteSymbolicStep,
    PermuteSymbolicStep,
    build_axis_permute_symbolic_program,
    build_permute_symbolic_program,
)
from einf.steps.reduce import ReduceSymbolicStep, build_reduce_symbolic_program

from .rearrange import build_rearrange_symbolic_plan


def _needs_reduction_input(
    original: AxisTerms,
    current: AxisTerms,
    phase: ReducerPhase,
    explicit_sizes_items: tuple[tuple[str, int], ...],
) -> bool:
    """Determine whether a later reducer can bind its axes from its operand."""
    if any(term.pack_names() for term in current):
        return True
    if isinstance(phase.reducer, ReducerName):
        return False

    local = dict(explicit_sizes_items).keys() | {
        term.name for term in current if isinstance(term, Axis)
    }
    missing = {
        name
        for term in current
        if isinstance(term, AxisExpr)
        for name in term.axis_names() - local
    }
    return bool(missing) and any(
        term.axis_names() & missing for term in original - current
    )


def _build_reduce_steps(
    *,
    lhs: AxisSide,
    reducer_plan: ReducerPlan,
    explicit_sizes_items: tuple[tuple[str, int], ...],
    is_default_reducer: bool,
) -> tuple[list[SymbolicStep], AxisSide]:
    """Build chained unary reduce steps, one primitive step per reducer phase."""
    current_terms = lhs[0]
    steps: list[SymbolicStep] = []
    for phase_index, phase in enumerate(reducer_plan):
        phase_axes = AxisTerms.from_spec(phase.axes)
        next_terms = current_terms - phase_axes
        phase_lhs = AxisSide((current_terms,))
        phase_rhs = AxisSide((next_terms,))
        needs_input = phase_index > 0 and _needs_reduction_input(
            lhs[0], current_terms, phase, explicit_sizes_items
        )
        steps.append(
            ReduceSymbolicStep(
                lhs=phase_lhs,
                rhs=phase_rhs,
                program=build_reduce_symbolic_program(
                    lhs=phase_lhs,
                    rhs=phase_rhs,
                    reducer=phase.reducer,
                    reduce_axes=phase_axes,
                    is_default_reducer=is_default_reducer and phase_index == 0,
                ),
                explicit_sizes_items=explicit_sizes_items,
                reduction_input=lhs[0] if needs_input else None,
            )
        )
        current_terms = next_terms
    return steps, AxisSide((current_terms,))


def build_reduce_symbolic_plan(
    ir_program: IRProgram,
    reducer_plan: ReducerPlan | None,
) -> SymbolicPlan:
    """Build one symbolic plan for ``reduce``.

    Parameters
    ----------
    ir_program : IRProgram
        Source-bound reduce IR.
    reducer_plan : ReducerPlan or None
        Ordered reducer phases, or ``None`` for the default sum reducer.

    Returns
    -------
    SymbolicPlan
        Reduce plan carrying ``ir_program.source``.

    Raises
    ------
    ValueError
        If the source is not unary.
    """
    lhs = ir_program.lhs
    rhs = ir_program.rhs
    explicit_sizes_items = ir_program.explicit_sizes_items
    if len(lhs) != 1 or len(rhs) != 1:
        raise ValueError("reduce symbolic plan requires unary lhs/rhs")

    resolved_reducer_plan = reducer_plan
    is_default_reducer = False
    if resolved_reducer_plan is None:
        is_default_reducer = True
        resolved_reducer_plan = (
            ReducerPhase(
                axes=lhs[0] - rhs[0],
                reducer="sum",
            ),
        )

    steps, reduce_rhs = _build_reduce_steps(
        lhs=lhs,
        reducer_plan=resolved_reducer_plan,
        explicit_sizes_items=explicit_sizes_items,
        is_default_reducer=is_default_reducer,
    )

    if reduce_rhs != rhs and reduce_rhs[0].term_counts() == rhs[0].term_counts():
        # Each surviving term, including a product, is still one physical axis
        # unless it is a pack. General rearrange would split products first.
        permutation = resolve_axis_permutation(reduce_rhs[0], rhs[0])
        if permutation is not None and not reduce_rhs.pack_names():
            steps.append(
                PermuteSymbolicStep(program=build_permute_symbolic_program(permutation))
            )
        else:
            steps.append(
                AxisPermuteSymbolicStep(
                    lhs=reduce_rhs,
                    rhs=rhs,
                    explicit_sizes_items=explicit_sizes_items,
                    program=build_axis_permute_symbolic_program(
                        reduce_rhs, rhs, explicit_sizes_items
                    ),
                    reduction_input=lhs[0],
                )
            )
    elif reduce_rhs != rhs:
        rearrange_ir_program = IRProgram.from_source(
            LoweringSignature(
                op_name="rearrange",
                signature=Signature(inputs=reduce_rhs, outputs=rhs),
                explicit_sizes_items=explicit_sizes_items,
            )
        )
        rearrange_plan = build_rearrange_symbolic_plan(
            rearrange_ir_program,
            None,
        )
        steps.extend(rearrange_plan.steps)

    return SymbolicPlan(
        source=ir_program.source,
        kind="reduce",
        steps=tuple(steps),
    )


__all__ = ["build_reduce_symbolic_plan"]
