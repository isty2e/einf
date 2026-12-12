from dataclasses import dataclass, field
from typing import ClassVar

import pytest

import einf.steps.reduce.step as reduce_step_module
from einf import ax, axes, einop, packs, reduce
from einf.axis import AxisSide, AxisTerms
from einf.backend import BACKEND_RESOLVER, BackendProfile
from einf.ir import LoweringSignature
from einf.lowering import DefaultLoweringProgram, StaticLoweringProgram
from einf.plans.abstract import AbstractPlan
from einf.plans.fusion import discover_step_fusions
from einf.plans.runners import RouteRunnerKernel, StepChainRunnerKernel
from einf.plans.scoring import SymbolicPlanScore
from einf.plans.symbolic import SymbolicPlan
from einf.reduction.callable import CallableReducerBinding
from einf.reduction.schema import ReducerName
from einf.signature import Signature
from einf.steps.axis_slice import AxisSliceSymbolicStep
from einf.steps.base import (
    RuntimeSpecializationContext,
    RuntimeStep,
    StepProgram,
    SymbolicStep,
    SymbolicStepScore,
)
from einf.steps.concat import ConcatSymbolicStep
from einf.steps.context import PlanSelectionContext
from einf.steps.einsum import (
    EinsumRuntimeStep,
    EinsumSymbolicStep,
    build_einsum_symbolic_program_from_equations,
)
from einf.steps.expand import (
    ExpandRuntimeStep,
    ExpandSymbolicStep,
    build_expand_symbolic_program,
)
from einf.steps.permute import (
    AxisPermuteSymbolicStep,
    PermuteRuntimeStep,
    PermuteSymbolicStep,
    build_axis_permute_symbolic_program,
)
from einf.steps.reduce import ReduceSymbolicStep
from einf.steps.reduce.step import (
    DynamicReduceRuntimeProgram,
    NamespaceReduceRuntimeProgram,
    NativePreferredReduceRuntimeProgram,
    ReduceRuntimeProgram,
    ReduceRuntimeStep,
    build_reduce_symbolic_program,
)
from einf.steps.reshape import ReshapeSymbolicStep
from einf.tensor_types import TensorLike


@dataclass(frozen=True, slots=True)
class _TestProgram(StepProgram):
    token: str = "test-program"


@dataclass(frozen=True, slots=True)
class _IdentityRuntimeStep(RuntimeStep[_TestProgram]):
    name: str
    input_arity: int
    output_arity: int
    program: _TestProgram = field(default_factory=_TestProgram)

    def run(
        self,
        tensors: tuple[TensorLike, ...],
        /,
    ) -> tuple[TensorLike, ...]:
        return tensors


@dataclass(frozen=True, slots=True)
class _IdentitySymbolicStep(SymbolicStep[_TestProgram]):
    name: str
    input_arity: int
    output_arity: int
    program: _TestProgram = field(default_factory=_TestProgram)

    def specialize(
        self,
        context: RuntimeSpecializationContext,
        /,
    ) -> RuntimeStep:
        _ = context
        return _IdentityRuntimeStep(
            name=self.name,
            input_arity=self.input_arity,
            output_arity=self.output_arity,
        )

    def score(self, context: PlanSelectionContext, /) -> SymbolicStepScore:
        _ = context
        return SymbolicStepScore(
            peak_einsum_numel=0,
            materialize_numel=0,
            allocation_count=0,
            kernel_count=1,
        )

    def specialization_depends_on_input_shapes(self) -> bool:
        return False


@dataclass(frozen=True, slots=True)
class _CountingSymbolicStep(SymbolicStep[_TestProgram]):
    name: str
    input_arity: int
    output_arity: int
    counter_key: str
    program: _TestProgram = field(default_factory=_TestProgram)
    calls: ClassVar[dict[str, int]] = {}

    def specialize(
        self,
        context: RuntimeSpecializationContext,
        /,
    ) -> RuntimeStep:
        _ = context
        current = self.calls.get(self.counter_key, 0)
        self.calls[self.counter_key] = current + 1
        return _IdentityRuntimeStep(
            name=self.name,
            input_arity=self.input_arity,
            output_arity=self.output_arity,
        )

    def score(self, context: PlanSelectionContext, /) -> SymbolicStepScore:
        _ = context
        return SymbolicStepScore(
            peak_einsum_numel=0,
            materialize_numel=0,
            allocation_count=0,
            kernel_count=1,
        )

    def specialization_depends_on_input_shapes(self) -> bool:
        return True


@dataclass(frozen=True, slots=True)
class _ScoredSymbolicStep(SymbolicStep[_TestProgram]):
    name: str
    input_arity: int
    output_arity: int
    step_score: SymbolicStepScore
    program: _TestProgram = field(default_factory=_TestProgram)

    def specialize(
        self,
        context: RuntimeSpecializationContext,
        /,
    ) -> RuntimeStep:
        _ = context
        return _IdentityRuntimeStep(
            name=self.name,
            input_arity=self.input_arity,
            output_arity=self.output_arity,
        )

    def score(self, context: PlanSelectionContext, /) -> SymbolicStepScore:
        _ = context
        return self.step_score

    def specialization_depends_on_input_shapes(self) -> bool:
        return False


@dataclass(frozen=True, slots=True)
class _CountingScoreSymbolicStep(SymbolicStep[_TestProgram]):
    name: str
    input_arity: int
    output_arity: int
    counter_key: str
    step_score: SymbolicStepScore
    program: _TestProgram = field(default_factory=_TestProgram)
    calls: ClassVar[dict[str, int]] = {}

    def specialize(
        self,
        context: RuntimeSpecializationContext,
        /,
    ) -> RuntimeStep:
        _ = context
        return _IdentityRuntimeStep(
            name=self.name,
            input_arity=self.input_arity,
            output_arity=self.output_arity,
        )

    def score(self, context: PlanSelectionContext, /) -> SymbolicStepScore:
        _ = context
        current = self.calls.get(self.counter_key, 0)
        self.calls[self.counter_key] = current + 1
        return self.step_score

    def specialization_depends_on_input_shapes(self) -> bool:
        return False


def _unary_side() -> tuple[AxisSide, AxisSide]:
    b, n, d = axes("b", "n", "d")
    lhs = AxisSide.from_spec(ax[b, n, d], side_name="lhs")
    rhs = AxisSide.from_spec(ax[b, d, n], side_name="rhs")
    return lhs, rhs


def _source(
    op_name: str,
    lhs: AxisSide,
    rhs: AxisSide,
    *,
    explicit_sizes_items: tuple[tuple[str, int], ...] = (),
) -> LoweringSignature:
    return LoweringSignature(
        op_name=op_name,
        signature=Signature(inputs=lhs, outputs=rhs),
        explicit_sizes_items=explicit_sizes_items,
    )


def _binary_contract_plan_with_one_candidate() -> AbstractPlan:
    b, n, d = axes("b", "n", "d")
    lhs = AxisSide.from_spec((ax[b, n], ax[n, d]), side_name="lhs")
    rhs = AxisSide.from_spec(ax[b, d], side_name="rhs")
    source = _source("contract", lhs, rhs)
    default_lowering = DefaultLoweringProgram()
    ir_program = default_lowering.ir_program(source)
    candidate = default_lowering.symbolic_candidates(ir_program=ir_program)[0]
    return AbstractPlan(
        source=source,
        lowering=StaticLoweringProgram(candidates=(candidate,), ir=ir_program),
    )


def test_abstract_plan_delegates_to_lowering_program() -> None:
    lhs, rhs = _unary_side()
    source = _source("rearrange", lhs, rhs)
    symbolic = SymbolicPlan(
        source=source,
        kind="rearrange",
        steps=(
            _IdentitySymbolicStep(
                name="identity",
                input_arity=1,
                output_arity=1,
            ),
        ),
    )
    lowering = StaticLoweringProgram(candidates=(symbolic,))
    abstract = AbstractPlan(
        source=source,
        lowering=lowering,
    )

    candidates = abstract.symbolic_candidates
    assert candidates == (symbolic,)


def test_symbolic_plan_execute_specializes_all_steps() -> None:
    pytest.importorskip("numpy")
    import numpy as np

    lhs, rhs = _unary_side()
    plan = SymbolicPlan(
        source=_source("rearrange", lhs, rhs),
        kind="identity",
        steps=(
            _IdentitySymbolicStep(
                name="identity",
                input_arity=1,
                output_arity=1,
            ),
        ),
    )
    context = RuntimeSpecializationContext(
        input_shapes=((2, 3),),
        backend_profile=None,
    )
    tensors = (np.zeros((2, 3)),)

    outputs = plan.execute(context, tensors)
    assert len(outputs) == 1
    np.testing.assert_array_equal(np.asarray(outputs[0]), np.zeros((2, 3)))


def test_symbolic_plan_execute_runs_steps_in_order() -> None:
    pytest.importorskip("numpy")
    import numpy as np

    lhs, rhs = _unary_side()
    plan = SymbolicPlan(
        source=_source("rearrange", lhs, rhs),
        kind="identity",
        steps=(
            _IdentitySymbolicStep(
                name="identity",
                input_arity=1,
                output_arity=1,
            ),
        ),
    )
    tensor = np.arange(6).reshape(2, 3)
    context = RuntimeSpecializationContext(
        input_shapes=((2, 3),),
        backend_profile=None,
    )

    outputs = plan.execute(context, (tensor,))
    assert len(outputs) == 1
    np.testing.assert_array_equal(np.asarray(outputs[0]), tensor)


def test_plan_construction_rejects_arity_mismatch() -> None:
    lhs, rhs = _unary_side()
    try:
        _ = SymbolicPlan(
            source=_source("rearrange", lhs, rhs),
            kind="bad",
            steps=(
                _IdentitySymbolicStep(
                    name="bad-step",
                    input_arity=2,
                    output_arity=1,
                ),
            ),
        )
    except ValueError as error:
        assert "expects 2 inputs" in str(error)
    else:
        raise AssertionError("expected ValueError for symbolic arity mismatch")


def test_symbolic_step_subclass_requires_program_annotation() -> None:
    with pytest.raises(TypeError, match="must annotate `program`"):

        @dataclass(frozen=True, slots=True)
        class _MissingProgramSymbolicStep(SymbolicStep[StepProgram]):
            name: str
            input_arity: int
            output_arity: int

            def specialize(
                self,
                context: RuntimeSpecializationContext,
                /,
            ) -> RuntimeStep:
                _ = context
                return _IdentityRuntimeStep(
                    name=self.name,
                    input_arity=self.input_arity,
                    output_arity=self.output_arity,
                )

            def score(
                self,
                context: PlanSelectionContext,
                /,
            ) -> SymbolicStepScore:
                _ = context
                return SymbolicStepScore(
                    peak_einsum_numel=0,
                    materialize_numel=0,
                    allocation_count=0,
                    kernel_count=1,
                )


def test_runtime_step_subclass_requires_program_annotation() -> None:
    with pytest.raises(TypeError, match="must annotate `program`"):

        @dataclass(frozen=True, slots=True)
        class _MissingProgramRuntimeStep(RuntimeStep[StepProgram]):
            name: str
            input_arity: int
            output_arity: int

            def run(
                self,
                tensors: tuple[TensorLike, ...],
                /,
            ) -> tuple[TensorLike, ...]:
                return tensors


def test_default_lowering_program_emits_expected_symbolic_steps() -> None:
    b, n, d, j = axes("b", "n", "d", "j")
    lhs = AxisSide.from_spec((ax[b, n, d], ax[d, j]), side_name="lhs")
    rhs = AxisSide.from_spec(ax[b, n, j], side_name="rhs")
    lowering = DefaultLoweringProgram()

    def lower_one(op_name: str, lhs_side: AxisSide, rhs_side: AxisSide) -> SymbolicPlan:
        ir_program = lowering.ir_program(_source(op_name, lhs_side, rhs_side))
        return lowering.symbolic_candidates(
            ir_program=ir_program,
        )[0]

    plan = lower_one("contract", lhs, rhs)
    assert isinstance(plan.steps[0], EinsumSymbolicStep)
    assert plan.input_arity == 2
    assert plan.output_arity == 1

    unary_lhs = AxisSide.from_spec(ax[b, n, d], side_name="lhs")
    unary_rhs = AxisSide.from_spec(ax[b, d, n], side_name="rhs")
    rearrange_plan = lower_one("rearrange", unary_lhs, unary_rhs)
    assert isinstance(rearrange_plan.steps[0], PermuteSymbolicStep)

    split_lhs = AxisSide.from_spec(ax[b, (n + d), j], side_name="lhs")
    split_rhs = AxisSide.from_spec(
        (ax[b, n, j], ax[b, d, j]),
        side_name="rhs",
    )
    split_plan = lower_one("rearrange", split_lhs, split_rhs)
    assert isinstance(split_plan.steps[0], AxisSliceSymbolicStep)

    concat_lhs = AxisSide.from_spec(
        (ax[b, n, j], ax[b, d, j]),
        side_name="lhs",
    )
    concat_rhs = AxisSide.from_spec(ax[b, (n + d), j], side_name="rhs")
    concat_plan = lower_one("rearrange", concat_lhs, concat_rhs)
    assert isinstance(concat_plan.steps[0], ConcatSymbolicStep)

    view_plan = lower_one("view", unary_lhs, unary_rhs)
    assert isinstance(view_plan.steps[0], PermuteSymbolicStep)

    view_additive_plan = lower_one(
        "view",
        AxisSide.from_spec(ax[b, (n + d)], side_name="lhs"),
        AxisSide.from_spec(ax[(n + d), b], side_name="rhs"),
    )
    assert isinstance(view_additive_plan.steps[0], PermuteSymbolicStep)

    a, c = axes("a", "c")
    view_reshape_plan = lower_one(
        "view",
        AxisSide.from_spec(ax[a, n, c], side_name="lhs"),
        AxisSide.from_spec(ax[(a * n), c], side_name="rhs"),
    )
    reshape_step = view_reshape_plan.steps[0]
    assert isinstance(reshape_step, ReshapeSymbolicStep)
    assert reshape_step.program.zero_copy_mode == "require_zero_copy"

    repeat_plan = lower_one("repeat", unary_lhs, unary_rhs)
    assert isinstance(repeat_plan.steps[0], PermuteSymbolicStep)

    repeat_expand_plan = lower_one(
        "repeat",
        AxisSide.from_spec(ax[b, n], side_name="lhs"),
        AxisSide.from_spec(ax[n, b, d], side_name="rhs"),
    )
    assert len(repeat_expand_plan.steps) == 2
    assert isinstance(repeat_expand_plan.steps[0], PermuteSymbolicStep)
    assert isinstance(repeat_expand_plan.steps[1], ExpandSymbolicStep)

    reduce_plan = lower_one("reduce", unary_lhs, unary_rhs)
    reduce_step = reduce_plan.steps[0]
    assert isinstance(reduce_step, ReduceSymbolicStep)
    assert reduce_step.reducer_label() == "sum(default)"

    einop_plan = lower_one("einop", unary_lhs, unary_rhs)
    assert len(einop_plan.steps) == 1
    assert isinstance(einop_plan.steps[0], PermuteSymbolicStep)

    einop_contract_plan = lower_one(
        "einop",
        AxisSide.from_spec((ax[b, n, d], ax[d, j]), side_name="lhs"),
        AxisSide.from_spec(ax[b, n, j], side_name="rhs"),
    )
    assert isinstance(einop_contract_plan.steps[0], EinsumSymbolicStep)


def test_symbolic_specialization_builds_fastpath_runtime_steps() -> None:
    pytest.importorskip("numpy")
    import numpy as np

    b, n, d, j = axes("b", "n", "d", "j")
    axis_permute_step = AxisPermuteSymbolicStep(
        lhs=AxisSide.from_spec(ax[b, n, d], side_name="lhs"),
        rhs=AxisSide.from_spec(ax[b, d, n], side_name="rhs"),
        program=build_axis_permute_symbolic_program(
            lhs=AxisSide.from_spec(ax[b, n, d], side_name="lhs"),
            rhs=AxisSide.from_spec(ax[b, d, n], side_name="rhs"),
            explicit_sizes_items=(),
        ),
    )
    expand_step = ExpandSymbolicStep(
        lhs=AxisSide.from_spec(ax[b, n], side_name="lhs"),
        rhs=AxisSide.from_spec(ax[b, n, d], side_name="rhs"),
        program=build_expand_symbolic_program(ax[b, n], ax[b, n, d]),
    )
    unary_context = RuntimeSpecializationContext(
        input_shapes=((2, 3, 4),),
        backend_profile=None,
    )
    expand_context = RuntimeSpecializationContext(
        input_shapes=((2, 3),),
        backend_profile=None,
    )

    permute_runtime = axis_permute_step.specialize(unary_context)
    expand_runtime = expand_step.specialize(expand_context)
    assert isinstance(permute_runtime, PermuteRuntimeStep)
    assert isinstance(expand_runtime, ExpandRuntimeStep)
    assert expand_runtime.program is not None

    einsum_step = EinsumSymbolicStep(
        program=build_einsum_symbolic_program_from_equations(
            equations=("abc,cd->abd",),
            input_arity=2,
            output_arity=1,
        )
    )
    left = np.zeros((2, 3, 4), dtype=np.float32)
    right = np.zeros((4, 5), dtype=np.float32)
    einsum_context = RuntimeSpecializationContext(
        input_shapes=((2, 3, 4), (4, 5)),
        backend_profile=BACKEND_RESOLVER.resolve(left, right, op_name="contract"),
    )
    einsum_runtime = einsum_step.specialize(einsum_context)
    assert isinstance(einsum_runtime, EinsumRuntimeStep)

    lowering = DefaultLoweringProgram()
    contract_lhs = AxisSide.from_spec(
        (ax[b, n, d], ax[d, j]),
        side_name="lhs",
    )
    contract_rhs = AxisSide.from_spec(ax[b, n, j], side_name="rhs")
    einop_contract_ir = lowering.ir_program(
        _source("einop", contract_lhs, contract_rhs)
    )
    einop_contract_plan = lowering.symbolic_candidates(
        ir_program=einop_contract_ir,
    )[0]
    contract_outputs = einop_contract_plan.execute(
        einsum_context,
        (left, right),
    )
    assert len(contract_outputs) == 1

    contract_ir = lowering.ir_program(_source("contract", contract_lhs, contract_rhs))
    contract_plan = lowering.symbolic_candidates(
        ir_program=contract_ir,
    )[0]
    assert contract_plan.kind == "contract"
    assert einop_contract_plan.kind == "contract"
    assert len(contract_plan.steps) == 1
    assert len(einop_contract_plan.steps) == 1

    contract_step = contract_plan.steps[0]
    einop_contract_step = einop_contract_plan.steps[0]
    assert isinstance(contract_step, EinsumSymbolicStep)
    assert isinstance(einop_contract_step, EinsumSymbolicStep)
    assert contract_step.program == einop_contract_step.program
    assert contract_step.preview_equations() == ("abc,cd->abd",)
    assert einop_contract_step.preview_equations() == ("abc,cd->abd",)
    assert contract_step.program.allow_native_matmul
    assert einop_contract_step.program.allow_native_matmul

    route_lhs = AxisSide.from_spec(
        (ax[b, n, d], ax[d, j]),
        side_name="lhs",
    )
    route_rhs = AxisSide.from_spec(
        (ax[d, j], ax[b, n, d]),
        side_name="rhs",
    )
    route_abstract_plan = AbstractPlan(
        source=_source("rearrange", route_lhs, route_rhs),
        lowering=DefaultLoweringProgram(),
    )
    routed_outputs = route_abstract_plan.execute(
        RuntimeSpecializationContext(
            input_shapes=((2, 3, 4), (4, 5)),
            backend_profile=None,
        ),
        (
            np.zeros((2, 3, 4), dtype=np.float32),
            np.zeros((4, 5), dtype=np.float32),
        ),
    )
    assert routed_outputs[0].shape == (4, 5)
    assert routed_outputs[1].shape == (2, 3, 4)


def test_reduce_symbolic_specialization_builds_runtime_program_taxonomy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("numpy")
    import numpy as np

    b, h, w, d = axes("b", "h", "w", "d")
    sum_step = ReduceSymbolicStep(
        lhs=AxisSide.from_spec(ax[b, h, w, d], side_name="lhs"),
        rhs=AxisSide.from_spec(ax[b, d], side_name="rhs"),
        program=build_reduce_symbolic_program(
            lhs=AxisSide.from_spec(ax[b, h, w, d], side_name="lhs"),
            rhs=AxisSide.from_spec(ax[b, d], side_name="rhs"),
            reducer=ReducerName.SUM,
            reduce_axes=AxisTerms.from_spec((h, w)),
            is_default_reducer=True,
        ),
    )
    tensor = np.zeros((2, 3, 4, 5), dtype=np.float32)
    numpy_profile = BACKEND_RESOLVER.resolve(tensor, op_name="reduce")
    runtime_context = RuntimeSpecializationContext(
        input_shapes=(tensor.shape,),
        backend_profile=numpy_profile,
    )
    sum_runtime = sum_step.specialize(runtime_context)
    assert isinstance(sum_runtime, ReduceRuntimeStep)
    assert isinstance(sum_runtime.program, ReduceRuntimeProgram)
    assert isinstance(sum_runtime.program, NativePreferredReduceRuntimeProgram)

    class NamespaceReducer:
        def __init__(self) -> None:
            self.__name__ = "custom.reducer"

        asarray = staticmethod(np.asarray)
        sum = staticmethod(np.sum)
        prod = staticmethod(np.prod)
        mean = staticmethod(np.mean)
        max = staticmethod(np.max)
        min = staticmethod(np.min)
        all = staticmethod(np.all)
        any = staticmethod(np.any)

    namespace_profile = BackendProfile(
        namespace=NamespaceReducer(),
    )
    monkeypatch.setattr(
        reduce_step_module, "get_backend_array_ops", lambda _family: None
    )
    namespace_runtime = sum_step.specialize(
        RuntimeSpecializationContext(
            input_shapes=(tensor.shape,),
            backend_profile=namespace_profile,
        )
    )
    assert isinstance(namespace_runtime, ReduceRuntimeStep)
    assert isinstance(namespace_runtime.program, ReduceRuntimeProgram)
    assert isinstance(namespace_runtime.program, NamespaceReduceRuntimeProgram)

    callable_step = ReduceSymbolicStep(
        lhs=AxisSide.from_spec(ax[b, h, w, d], side_name="lhs"),
        rhs=AxisSide.from_spec(ax[b, d], side_name="rhs"),
        program=build_reduce_symbolic_program(
            lhs=AxisSide.from_spec(ax[b, h, w, d], side_name="lhs"),
            rhs=AxisSide.from_spec(ax[b, d], side_name="rhs"),
            reducer=CallableReducerBinding(
                lambda value, axis: np.sum(value, axis=axis)
            ),
            reduce_axes=AxisTerms.from_spec((h, w)),
            is_default_reducer=False,
        ),
    )
    callable_runtime = callable_step.specialize(runtime_context)
    assert isinstance(callable_runtime, ReduceRuntimeStep)
    assert isinstance(callable_runtime.program, ReduceRuntimeProgram)
    assert isinstance(callable_runtime.program, DynamicReduceRuntimeProgram)


def test_reduction_plan_keys_pack_bindings_by_original_shape() -> None:
    np = pytest.importorskip("numpy")
    left, right = packs("left", "right")
    (marker,) = axes("marker")
    op = reduce(ax[left, marker, right], ax[right, left]).with_sizes(marker=3)
    plan = op.abstract_plan.symbolic_candidates[0]
    source = np.arange(12).reshape(3, 2, 2)
    profile = BACKEND_RESOLVER.resolve(source, op_name="reduce")
    first = RuntimeSpecializationContext((source.shape,), profile)
    first_steps = plan.specialize(first)
    for position in (0, 1, 0):
        tensor = np.moveaxis(source, 0, position)
        context = RuntimeSpecializationContext((tensor.shape,), profile)
        assert (plan.specialize(context) is first_steps) == (position == 0)
        matrix = source.sum(axis=0)
        expected = matrix.T if position == 1 else matrix
        np.testing.assert_array_equal(plan.execute(context, (tensor,))[0], expected)
        np.testing.assert_array_equal(
            plan.execute_single_output(context, (tensor,)), expected
        )


def test_reduce_repeat_fusion_uses_original_size_and_permuted_intermediate() -> None:
    np = pytest.importorskip("numpy")
    b, n, d, j = axes("b", "n", "d", "j")
    fixed = einop(ax[b, n, d], ax[n, b, j]).with_sizes(j=2).reduce_by("max")
    derived = einop(ax[b, n, d], ax[n, b, d + d]).reduce_by("max")
    assert not fixed.abstract_plan.specialization_depends_on_input_shapes(1)
    assert derived.abstract_plan.specialization_depends_on_input_shapes(1)

    plan = derived.abstract_plan.symbolic_candidates[0]
    for depth in (4, 5, 4):
        tensor = np.arange(6 * depth).reshape(2, 3, depth)
        context = RuntimeSpecializationContext(
            (tensor.shape,), BACKEND_RESOLVER.resolve(tensor, op_name="einop")
        )
        steps = plan.specialize(context)
        (fusion,) = discover_step_fusions(steps)
        assert (fusion.start, fusion.stop) == (1, 3)
        matrix = tensor.max(axis=-1).T
        expected = np.repeat(matrix[:, :, None], 2 * depth, axis=-1)
        reduced = steps[0].run_unary(tensor)
        np.testing.assert_array_equal(fusion.tuple_runner((reduced,))[0], expected)
        np.testing.assert_array_equal(
            plan.execute_single_output(context, (tensor,)), expected
        )
        np.testing.assert_array_equal(derived(tensor), expected)
        np.testing.assert_array_equal(fixed(tensor), expected[:, :, :2])


def test_symbolic_plan_execute_caches_step_specialization_per_runtime_key() -> None:
    pytest.importorskip("numpy")
    import numpy as np

    _CountingSymbolicStep.calls.clear()
    step = _CountingSymbolicStep(
        name="counting",
        input_arity=1,
        output_arity=1,
        counter_key="cache-hit",
    )
    lhs, rhs = _unary_side()
    plan = SymbolicPlan(
        source=_source("rearrange", lhs, rhs),
        kind="counting",
        steps=(step,),
    )
    context = RuntimeSpecializationContext(
        input_shapes=((2, 3),),
        backend_profile=None,
    )
    tensors = (np.zeros((2, 3)),)

    _ = plan.execute(context, tensors)
    _ = plan.execute(context, tensors)
    assert _CountingSymbolicStep.calls["cache-hit"] == 1

    second_context = RuntimeSpecializationContext(
        input_shapes=((2, 4),),
        backend_profile=None,
    )
    second_tensors = (np.zeros((2, 4)),)
    _ = plan.execute(second_context, second_tensors)
    assert _CountingSymbolicStep.calls["cache-hit"] == 2


def test_symbolic_plan_specialization_reuses_retained_entries_and_rebuilds_evicted() -> (
    None
):
    counter_key = "bounded-specialization"
    _CountingSymbolicStep.calls[counter_key] = 0
    lhs, rhs = _unary_side()
    plan = SymbolicPlan(
        source=_source("rearrange", lhs, rhs),
        kind="counting",
        steps=(
            _CountingSymbolicStep(
                name="counting",
                input_arity=1,
                output_arity=1,
                counter_key=counter_key,
            ),
        ),
    )
    cache = plan._runtime.runtime_steps
    cache.max_entries = 2
    first, second, third = (
        RuntimeSpecializationContext(
            input_shapes=((1, dimension, 3),),
            backend_profile=None,
        )
        for dimension in (2, 4, 6)
    )

    first_steps = plan.specialize(first)
    second_steps = plan.specialize(second)
    assert plan.specialize(first) is first_steps
    assert _CountingSymbolicStep.calls[counter_key] == 2

    plan.specialize(third)
    assert len(cache._entries) == 2
    assert cache.get(second) is None
    assert plan.specialize(first) is first_steps
    assert _CountingSymbolicStep.calls[counter_key] == 3

    rebuilt_steps = plan.specialize(second)
    assert rebuilt_steps is not second_steps
    assert plan.specialize(second) is rebuilt_steps
    assert _CountingSymbolicStep.calls[counter_key] == 4
    assert len(cache._entries) == 2


@pytest.mark.parametrize("failure", ["exception", "input_arity", "output_arity"])
def test_symbolic_plan_specialization_retries_after_later_step_failure(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    first_key = f"retry-first-{failure}"
    second_key = f"retry-second-{failure}"
    _CountingSymbolicStep.calls[first_key] = 0
    _CountingSymbolicStep.calls[second_key] = 0
    original_specialize = _CountingSymbolicStep.specialize

    def fail_later_step_once(
        step: _CountingSymbolicStep,
        context: RuntimeSpecializationContext,
        /,
    ) -> RuntimeStep:
        runtime_step = original_specialize(step, context)
        if step.counter_key != second_key or step.calls[second_key] != 1:
            return runtime_step

        if failure == "exception":
            raise ValueError("controlled specialization failure")

        return _IdentityRuntimeStep(
            name=step.name,
            input_arity=2 if failure == "input_arity" else 1,
            output_arity=2 if failure == "output_arity" else 1,
        )

    monkeypatch.setattr(_CountingSymbolicStep, "specialize", fail_later_step_once)
    lhs, rhs = _unary_side()
    plan = SymbolicPlan(
        source=_source("rearrange", lhs, rhs),
        kind="counting",
        steps=tuple(
            _CountingSymbolicStep(
                name=key,
                input_arity=1,
                output_arity=1,
                counter_key=key,
            )
            for key in (first_key, second_key)
        ),
    )
    context = RuntimeSpecializationContext(
        input_shapes=((1, 2, 3),),
        backend_profile=None,
    )

    expected_message = {
        "exception": "controlled specialization failure",
        "input_arity": "input arity drift",
        "output_arity": "output arity drift",
    }[failure]
    with pytest.raises(ValueError, match=expected_message):
        plan.specialize(context)

    assert plan._runtime.runtime_steps.get(context) is None
    assert _CountingSymbolicStep.calls[first_key] == 1
    assert _CountingSymbolicStep.calls[second_key] == 1

    steps = plan.specialize(context)
    assert len(steps) == 2
    assert all(step.input_arity == step.output_arity == 1 for step in steps)
    assert plan.specialize(context) is steps
    assert _CountingSymbolicStep.calls[first_key] == 2
    assert _CountingSymbolicStep.calls[second_key] == 2


def test_select_symbolic_plan_prefers_lower_score() -> None:
    lhs, rhs = _unary_side()
    source = _source("rearrange", lhs, rhs)
    higher = SymbolicPlan(
        source=source,
        kind="higher",
        steps=(
            _ScoredSymbolicStep(
                name="higher-step",
                input_arity=1,
                output_arity=1,
                step_score=SymbolicStepScore(
                    peak_einsum_numel=100,
                    materialize_numel=0,
                    allocation_count=1,
                    kernel_count=1,
                ),
            ),
        ),
    )
    lower = SymbolicPlan(
        source=source,
        kind="lower",
        steps=(
            _ScoredSymbolicStep(
                name="lower-step",
                input_arity=1,
                output_arity=1,
                step_score=SymbolicStepScore(
                    peak_einsum_numel=10,
                    materialize_numel=0,
                    allocation_count=1,
                    kernel_count=1,
                ),
            ),
        ),
    )
    context = RuntimeSpecializationContext(
        input_shapes=((2, 3),),
        backend_profile=None,
    )
    abstract = AbstractPlan(
        source=source,
        lowering=StaticLoweringProgram(candidates=(higher, lower)),
    )
    selected = abstract.select_symbolic_plan(
        PlanSelectionContext(input_shapes=context.input_shapes, explicit_sizes={})
    )
    assert selected.kind == "lower"
    assert selected.score(
        PlanSelectionContext(input_shapes=context.input_shapes, explicit_sizes={})
    ) == SymbolicPlanScore(
        peak_einsum_numel=10,
        pre_einsum_materialize_numel=0,
        post_einsum_materialize_numel=0,
        allocation_count=1,
        kernel_count=1,
        step_count=1,
    )


def test_select_symbolic_plan_rejects_excess_context_inputs() -> None:
    lhs, rhs = _unary_side()
    source = _source("rearrange", lhs, rhs)
    candidate = SymbolicPlan(
        source=source,
        kind="route",
        steps=(),
    )
    abstract = AbstractPlan(
        source=source,
        lowering=StaticLoweringProgram(candidates=(candidate,)),
    )
    context = PlanSelectionContext(
        input_shapes=((2, 3, 4), (4, 5)),
        explicit_sizes={},
    )

    with pytest.raises(ValueError, match="input arity 2"):
        abstract.select_symbolic_plan(context)


def test_select_symbolic_plan_rejects_missing_context_inputs() -> None:
    abstract = _binary_contract_plan_with_one_candidate()
    context = PlanSelectionContext(
        input_shapes=((2, 3),),
        explicit_sizes={},
    )

    with pytest.raises(ValueError, match="input arity 1"):
        abstract.select_symbolic_plan(context)


def test_select_symbolic_plan_uses_selection_cache() -> None:
    _CountingScoreSymbolicStep.calls.clear()
    lhs, rhs = _unary_side()
    source = _source(
        "rearrange",
        lhs,
        rhs,
        explicit_sizes_items=(("n", 3),),
    )
    higher = SymbolicPlan(
        source=source,
        kind="higher",
        steps=(
            _CountingScoreSymbolicStep(
                name="higher-step",
                input_arity=1,
                output_arity=1,
                counter_key="higher",
                step_score=SymbolicStepScore(
                    peak_einsum_numel=100,
                    materialize_numel=10,
                    allocation_count=1,
                    kernel_count=1,
                ),
            ),
        ),
    )
    lower = SymbolicPlan(
        source=source,
        kind="lower",
        steps=(
            _CountingScoreSymbolicStep(
                name="lower-step",
                input_arity=1,
                output_arity=1,
                counter_key="lower",
                step_score=SymbolicStepScore(
                    peak_einsum_numel=10,
                    materialize_numel=10,
                    allocation_count=1,
                    kernel_count=1,
                ),
            ),
        ),
    )
    context = RuntimeSpecializationContext(
        input_shapes=((2, 3),),
        backend_profile=None,
    )
    abstract = AbstractPlan(
        source=source,
        lowering=StaticLoweringProgram(candidates=(higher, lower)),
    )

    first = abstract.select_symbolic_plan(
        PlanSelectionContext(
            input_shapes=context.input_shapes,
            explicit_sizes={"n": 3},
        )
    )
    second = abstract.select_symbolic_plan(
        PlanSelectionContext(
            input_shapes=context.input_shapes,
            explicit_sizes={"n": 3},
        )
    )
    assert first.kind == "lower"
    assert second.kind == "lower"
    assert _CountingScoreSymbolicStep.calls == {"higher": 1, "lower": 1}


def test_abstract_plan_execute_runs_symbolic_then_runtime() -> None:
    pytest.importorskip("numpy")
    import numpy as np

    lhs, rhs = _unary_side()
    source = _source("rearrange", lhs, rhs)
    symbolic = SymbolicPlan(
        source=source,
        kind="identity",
        steps=(
            _IdentitySymbolicStep(
                name="identity",
                input_arity=1,
                output_arity=1,
            ),
        ),
    )
    abstract = AbstractPlan(
        source=source,
        lowering=StaticLoweringProgram(candidates=(symbolic,)),
    )
    tensor = np.arange(6).reshape(2, 3)
    context = RuntimeSpecializationContext(
        input_shapes=((2, 3),),
        backend_profile=None,
    )

    outputs = abstract.execute(context, (tensor,))
    assert len(outputs) == 1
    np.testing.assert_array_equal(np.asarray(outputs[0]), tensor)


def test_abstract_plan_execute_rearrange_runs_real_runtime_step() -> None:
    pytest.importorskip("numpy")
    import numpy as np

    b, n, d = axes("b", "n", "d")
    lhs = AxisSide.from_spec(ax[b, n, d], side_name="lhs")
    rhs = AxisSide.from_spec(ax[b, d, n], side_name="rhs")
    abstract = AbstractPlan(
        source=_source("rearrange", lhs, rhs),
        lowering=DefaultLoweringProgram(),
    )
    tensor = np.arange(24).reshape(2, 3, 4)
    context = RuntimeSpecializationContext(
        input_shapes=((2, 3, 4),),
        backend_profile=None,
    )

    outputs = abstract.execute(context, (tensor,))
    assert len(outputs) == 1
    assert outputs[0].shape == (2, 4, 3)
    np.testing.assert_array_equal(
        np.asarray(outputs[0]), np.transpose(tensor, (0, 2, 1))
    )


def test_abstract_plan_execute_einop_contract_runs_real_runtime_step() -> None:
    pytest.importorskip("numpy")
    import numpy as np

    b, n, d, j = axes("b", "n", "d", "j")
    lhs = AxisSide.from_spec((ax[b, n, d], ax[d, j]), side_name="lhs")
    rhs = AxisSide.from_spec(ax[b, n, j], side_name="rhs")
    abstract = AbstractPlan(
        source=_source("einop", lhs, rhs),
        lowering=DefaultLoweringProgram(),
    )
    left = np.arange(24).reshape(2, 3, 4).astype(np.float32)
    right = np.arange(20).reshape(4, 5).astype(np.float32)
    context = RuntimeSpecializationContext(
        input_shapes=((2, 3, 4), (4, 5)),
        backend_profile=None,
    )

    outputs = abstract.execute(context, (left, right))
    assert len(outputs) == 1
    expected = np.einsum("bnd,dj->bnj", left, right)
    np.testing.assert_allclose(np.asarray(outputs[0]), expected)


def test_abstract_plan_builds_route_runner_kernel() -> None:
    pytest.importorskip("numpy")
    import numpy as np

    b, n, d, j = axes("b", "n", "d", "j")
    lhs = AxisSide.from_spec(
        (ax[b, n, d], ax[d, j]),
        side_name="lhs",
    )
    rhs = AxisSide.from_spec(
        (ax[d, j], ax[b, n, d]),
        side_name="rhs",
    )
    abstract = AbstractPlan(
        source=_source("rearrange", lhs, rhs),
        lowering=DefaultLoweringProgram(),
    )
    context = RuntimeSpecializationContext(
        input_shapes=((2, 3, 4), (4, 5)),
        backend_profile=None,
    )
    tensors = (
        np.zeros((2, 3, 4), dtype=np.float32),
        np.zeros((4, 5), dtype=np.float32),
    )

    symbolic_plan = abstract._select_runtime_symbolic_plan(context=context)
    runner_kernel = abstract._build_runner_kernel(
        symbolic_plan=symbolic_plan,
        context=context,
        tensors=tensors,
    )

    assert isinstance(runner_kernel, RouteRunnerKernel)
    assert runner_kernel.input_arity == 2
    assert runner_kernel.output_indices == (1, 0)


def test_runtime_selection_rejects_excess_context_inputs() -> None:
    lhs, rhs = _unary_side()
    source = _source("rearrange", lhs, rhs)
    candidate = SymbolicPlan(
        source=source,
        kind="route",
        steps=(),
    )
    abstract = AbstractPlan(
        source=source,
        lowering=StaticLoweringProgram(candidates=(candidate,)),
    )
    context = RuntimeSpecializationContext(
        input_shapes=((2, 3, 4), (4, 5)),
        backend_profile=None,
    )

    with pytest.raises(ValueError, match="input arity 2"):
        abstract._select_runtime_symbolic_plan(context=context)


def test_runtime_selection_rejects_missing_context_inputs() -> None:
    abstract = _binary_contract_plan_with_one_candidate()
    context = RuntimeSpecializationContext(
        input_shapes=((2, 3),),
        backend_profile=None,
    )

    with pytest.raises(ValueError, match="input arity 1"):
        abstract._select_runtime_symbolic_plan(context=context)


def test_abstract_plan_builds_step_chain_runner_kernel() -> None:
    pytest.importorskip("numpy")
    import numpy as np

    lhs, rhs = _unary_side()
    source = _source("rearrange", lhs, rhs)
    symbolic = SymbolicPlan(
        source=source,
        kind="identity",
        steps=(
            _IdentitySymbolicStep(
                name="identity",
                input_arity=1,
                output_arity=1,
            ),
        ),
    )
    abstract = AbstractPlan(
        source=source,
        lowering=StaticLoweringProgram(candidates=(symbolic,)),
    )
    context = RuntimeSpecializationContext(
        input_shapes=((2, 3),),
        backend_profile=None,
    )
    tensor = np.arange(6).reshape(2, 3)

    symbolic_plan = abstract._select_runtime_symbolic_plan(context=context)
    runner_kernel = abstract._build_runner_kernel(
        symbolic_plan=symbolic_plan,
        context=context,
        tensors=(tensor,),
    )

    assert isinstance(runner_kernel, StepChainRunnerKernel)
    assert runner_kernel.input_arity == 1
    assert runner_kernel.output_arity == 1
    assert len(runner_kernel.runtime_steps) == 1
