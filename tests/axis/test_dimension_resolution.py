from unittest.mock import patch

import pytest

from einf import ErrorCode, Signature, ValidationError, ax, axes, packs
from einf.solver import solve_dimensions, validate_dimensions
from einf.solver.matching import PartialState, ShapeMatcher
from einf.solver.search import DimensionAmbiguity, DimensionRequest


def test_request_searches_do_not_consult_or_publish_eager_bindings() -> None:
    i, j = axes("uncached_i", "uncached_j")
    (batch,) = packs("uncached_batch")
    signature = Signature(inputs=(ax[batch, i * j],), outputs=(ax[batch, j, i],))
    sizes = {i.name: 2}

    with patch("einf.solver.api._SOLVE_CACHE", spec_set=[]) as forbidden:
        request = DimensionRequest(signature, ((4, 6),), explicit_sizes=sizes)
        sizes[i.name] = 3
        request.validate()
        first = request.search().run()
        assert first.axis_sizes == {i.name: 2, j.name: 3}
        first.axis_sizes.clear()
        first.pack_sizes.clear()
        second = request.search().run()
        assert second.axis_sizes == {i.name: 2, j.name: 3}
        assert second.pack_sizes == {batch.name: (4,)}
        assert not forbidden.mock_calls


def test_repeated_matches_with_reordered_bindings_are_one_assignment() -> None:
    i, j = axes("duplicate_i", "duplicate_j")
    signature = Signature(inputs=(ax[i, j],), outputs=(ax[j, i],))
    request = DimensionRequest(signature, ((2, 3),))
    matches = (
        PartialState({i.name: 2, j.name: 3}, {}, ()),
        PartialState({j.name: 3, i.name: 2}, {}, ()),
    )

    with patch.object(ShapeMatcher, "match_axis_list", return_value=matches):
        assert request.search().run().axis_sizes == {i.name: 2, j.name: 3}


def test_eager_cache_separates_bindings_and_shares_only_unique_solutions() -> None:
    i, j, k = axes("cache_i", "cache_j", "cache_k")
    (batch,) = packs("cache_batch")
    signature = Signature(inputs=(ax[batch, i * j, k],), outputs=(ax[batch, i, j],))
    shapes = ((7, 12, 5),)
    sizes = {i.name: 3, k.name: 5}

    with patch("einf.solver.api._SOLVE_CACHE.put") as publish:
        validate_dimensions(signature, shapes, explicit_sizes=sizes)
        validate_dimensions(signature, shapes)
        with pytest.raises(ValidationError, match="multiple valid assignments"):
            solve_dimensions(signature, shapes)
        publish.assert_not_called()

    first = solve_dimensions(signature, shapes, explicit_sizes=sizes)
    first.axis_sizes.clear()
    first.pack_sizes.clear()
    reordered = {k.name: 5, i.name: 3}
    with patch.object(DimensionRequest, "search", side_effect=AssertionError):
        validate_dimensions(signature, shapes, explicit_sizes=reordered)
        hit = solve_dimensions(signature, shapes, explicit_sizes=reordered)
        assert hit.axis_sizes == {i.name: 3, j.name: 4, k.name: 5}
        assert hit.pack_sizes == {batch.name: (7,)}
        hit.pack_sizes.clear()
        assert solve_dimensions(
            signature, shapes, explicit_sizes=reordered
        ).pack_sizes == {batch.name: (7,)}

    other = solve_dimensions(signature, shapes, explicit_sizes={i.name: 4, k.name: 5})
    assert other.axis_sizes[j.name] == 3
    with pytest.raises(ValidationError, match="multiple valid assignments"):
        solve_dimensions(signature, shapes)


def test_cache_hits_cannot_bypass_shape_or_size_validation() -> None:
    (i,) = axes("cached_one")
    signature = Signature(inputs=(ax[i],), outputs=(ax[i],))
    solve_dimensions(signature, ((1,),), explicit_sizes={i.name: 1})

    for check in (validate_dimensions, solve_dimensions):
        with pytest.raises(TypeError, match="shape entries must be integers"):
            check(signature, ((True,),), explicit_sizes={i.name: 1})
        with pytest.raises(TypeError, match="must be an int"):
            check(signature, ((1,),), explicit_sizes={i.name: True})


def test_feasible_request_preserves_each_ambiguity_reason() -> None:
    i, j = axes("free_i", "free_j")
    left, right = packs("free_left", "free_right")
    for signature, ambiguity, message in (
        (
            Signature(inputs=(ax[i],), outputs=(ax[j, left],)),
            DimensionAmbiguity.UNRESOLVED_PACK,
            "cannot uniquely determine axis packs from inputs",
        ),
        (
            Signature(inputs=(ax[i],), outputs=(ax[j],)),
            DimensionAmbiguity.UNRESOLVED_AXIS,
            "cannot uniquely determine all axis variables",
        ),
        (
            Signature(inputs=(ax[left, right],), outputs=(ax[right, left],)),
            DimensionAmbiguity.MULTIPLE_ASSIGNMENTS,
            "found multiple valid assignments",
        ),
    ):
        request = DimensionRequest(signature, ((3,),))
        request.validate()
        assert request.search().resolve() is ambiguity

        with pytest.raises(ValidationError) as failure:
            solve_dimensions(signature, ((3,),))
        assert failure.value.message == f"ambiguous dims: dim solver {message}"
        assert failure.value.code == ErrorCode.AMBIGUOUS_DIMS.value
        assert failure.value.data == {}
