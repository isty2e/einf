from unittest.mock import patch

import pytest

from einf import ErrorCode, Signature, ValidationError, ax, axes
from einf.steps.context import RuntimeExecutionContext


def test_linked_reduction_constraints_resolve_without_speculative_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    n, j, d, marker = axes("linked_n", "linked_j", "linked_d", "linked_marker")
    consumer = Signature(inputs=(ax[n + d],), outputs=(ax[n + d, marker],))

    def unexpected_diagnostic(*args: object, **kwargs: object) -> None:
        pytest.fail("a valid projection constructed a validation error")

    monkeypatch.setattr(ValidationError, "__init__", unexpected_diagnostic)
    context = RuntimeExecutionContext.after_reduction(
        original_terms=ax[n + j, j + j, n + d],
        input_shapes=((5, 4, 6),),
        signature=consumer,
        explicit_sizes={marker.name: 2},
    )

    assert context.axis_sizes == {n.name: 3, j.name: 2, d.name: 3, marker.name: 2}
    assert context.lhs_terms == consumer.inputs
    assert context.rhs_terms == consumer.outputs


def test_reduction_reports_the_final_ambiguity() -> None:
    n, j, d = axes("remaining_n", "remaining_j", "remaining_d")
    # The first projection leaves j free. Adding n+j constrains j but admits
    # several assignments, so only the second diagnosis applies.
    consumer = Signature(inputs=(ax[n + d],), outputs=(ax[n + d, j],))

    with pytest.raises(ValidationError) as failure:
        RuntimeExecutionContext.after_reduction(
            original_terms=ax[n + j, n + d],
            input_shapes=((5, 6),),
            signature=consumer,
            explicit_sizes={},
        )

    assert failure.value.code == ErrorCode.AMBIGUOUS_DIMS.value
    assert (
        failure.value.message
        == "ambiguous dims: dim solver found multiple valid assignments"
    )


@pytest.mark.parametrize(
    "code", [ErrorCode.INCONSISTENT_DIMS, ErrorCode.DIM_SOLVE_TOO_COMPLEX]
)
def test_reduction_does_not_retry_terminal_failures(code: ErrorCode) -> None:
    n, j, d = axes("terminal_n", "terminal_j", "terminal_d")
    consumer = Signature(inputs=(ax[n + d],), outputs=(ax[n + d],))
    error = ValidationError(code=code, message="terminal solver failure")

    with (
        patch("einf.steps.context.resolve_dimensions", side_effect=error) as resolve,
        pytest.raises(ValidationError) as failure,
    ):
        RuntimeExecutionContext.after_reduction(
            original_terms=ax[n + j, j + j, n + d],
            input_shapes=((5, 4, 6),),
            signature=consumer,
            explicit_sizes={},
        )

    assert failure.value is error
    resolve.assert_called_once()
