from __future__ import annotations

import pytest
import torch

from startorch import Model
from startorch.core.expr import make_context
from startorch.core.var import Var
from startorch.laws import Integer, Normal
from startorch.temporal import Arange, Periodic, SegmentIndex, Segments

##############################
#     Tests for Periodic     #
##############################


def test_periodic_values() -> None:
    assert Periodic(Arange(), 3).sample(1, length=7).tolist() == [[0, 1, 2, 0, 1, 2, 0]]


def test_periodic_longer_than_length() -> None:
    assert Periodic(Arange(), 5).sample(1, length=3).tolist() == [[0, 1, 2]]


def test_periodic_variable() -> None:
    model = Model({"x": Arange(), "y": Periodic("x", 2)})
    assert model.sample(1, length=5)["y"].tolist() == [[0, 1, 0, 1, 0]]


def test_periodic_input_context() -> None:
    context = make_context(2, length=9, rng=1, device="cpu")
    assert Periodic(Arange(), 3).input_context(context).length == 3


def test_periodic_value_without_time_axis() -> None:
    with pytest.raises(ValueError, match=r"needs a time axis"):
        Periodic(Normal(), 2).sample(2, length=3)


def test_periodic_without_length() -> None:
    with pytest.raises(ValueError, match=r"`length` is required"):
        Periodic(Arange(), 2).sample(2)


def test_periodic_compute_over_time_without_length() -> None:
    context = make_context(2, length=None, rng=1, device="cpu")
    with pytest.raises(ValueError, match=r"`length` is required"):
        Periodic(Arange(), 2).compute_over_time({}, {}, context=context, stream=context.stream)


def test_periodic_compute() -> None:
    context = make_context(2, length=3, rng=1, device="cpu")
    with pytest.raises(ValueError, match=r"computed with compute_over_time"):
        Periodic(Arange(), 2).compute({}, {}, context=context, stream=context.stream)


def test_periodic_noise_shape() -> None:
    assert Periodic(Normal(time=True), 2).sample(4, length=6, rng=1).shape == (4, 6)


def test_periodic_noise_same_seed() -> None:
    expr = Periodic(Normal(time=True), 2)
    assert torch.equal(expr.sample(4, length=6, rng=1), expr.sample(4, length=6, rng=1))


def test_periodic_noise_different_seeds() -> None:
    expr = Periodic(Normal(time=True), 2)
    assert not torch.equal(expr.sample(4, length=6, rng=1), expr.sample(4, length=6, rng=2))


def test_periodic_noise_config_round_trip() -> None:
    expr = Periodic(Normal(time=True), 2)
    resolved = type(expr).resolve(expr.to_config())
    assert torch.equal(resolved.sample(3, length=5, rng=1), expr.sample(3, length=5, rng=1))


def test_periodic_incorrect_period() -> None:
    with pytest.raises(ValueError, match=r"period"):
        Periodic(Arange(), 0)


##################################
#     Tests for SegmentIndex     #
##################################


def test_segment_index_values() -> None:
    assert SegmentIndex([2, 4]).sample(1, length=6).tolist() == [[0, 0, 1, 1, 2, 2]]


def test_segment_index_empty_segment() -> None:
    assert SegmentIndex([0, 0]).sample(1, length=2).tolist() == [[2, 2]]


def test_segment_index_without_changepoints() -> None:
    assert SegmentIndex([]).sample(1, length=2).tolist() == [[0, 0]]


def test_segment_index_infer() -> None:
    assert SegmentIndex([1]).infer({"0": Var("int", ())}) == Var("int", time=True, categories=2)


def test_segment_index_repr_args() -> None:
    assert SegmentIndex([2, 4])._get_repr_args() == {"changepoints": [2, 4]}


@pytest.mark.parametrize("changepoints", [[4, 2], [7], [-1]])
def test_segment_index_invalid_values(changepoints: list[int]) -> None:
    with pytest.raises(ValueError, match=r"have to increase"):
        SegmentIndex(changepoints).sample(1, length=6)


def test_segment_index_float_changepoint() -> None:
    with pytest.raises(TypeError, match=r"has to be an integer"):
        SegmentIndex([1.5]).sample(1, length=6)


def test_segment_index_vector_changepoint() -> None:
    with pytest.raises(ValueError, match=r"one integer for each example"):
        SegmentIndex([Integer(1, 3, shape=(2,))]).sample(1, length=6)


def test_segment_index_without_length() -> None:
    with pytest.raises(ValueError, match=r"`length` is required"):
        SegmentIndex([1]).sample(2)


def test_segment_index_compute_over_time_without_length() -> None:
    context = make_context(2, length=None, rng=1, device="cpu")
    with pytest.raises(ValueError, match=r"`length` is required"):
        SegmentIndex([1]).compute_over_time({}, {}, context=context, stream=context.stream)


def test_segment_index_compute() -> None:
    context = make_context(2, length=3, rng=1, device="cpu")
    with pytest.raises(ValueError, match=r"computed with compute_over_time"):
        SegmentIndex([1]).compute({}, {}, context=context, stream=context.stream)


def test_segment_index_drawn_shape() -> None:
    assert SegmentIndex([Integer(1, 6)]).sample(4, length=6, rng=1).shape == (4, 6)


def test_segment_index_drawn_same_seed() -> None:
    expr = SegmentIndex([Integer(1, 6)])
    assert torch.equal(expr.sample(4, length=6, rng=1), expr.sample(4, length=6, rng=1))


def test_segment_index_drawn_different_seeds() -> None:
    expr = SegmentIndex([Integer(1, 6)])
    assert not torch.equal(expr.sample(4, length=6, rng=1), expr.sample(4, length=6, rng=2))


def test_segment_index_drawn_config_round_trip() -> None:
    expr = SegmentIndex([Integer(1, 6)])
    resolved = type(expr).resolve(expr.to_config())
    assert torch.equal(resolved.sample(3, length=5, rng=1), expr.sample(3, length=5, rng=1))


def test_segment_index_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"changepoints"):
        SegmentIndex(2)


##############################
#     Tests for Segments     #
##############################


def test_segments_values() -> None:
    assert Segments([0.0, 1.0], [2]).sample(1, length=4).tolist() == [[0.0, 0.0, 1.0, 1.0]]


def test_segments_repr_args() -> None:
    assert Segments([0.0, 1.0], [2])._get_repr_args() == {
        "components": [0.0, 1.0],
        "changepoints": [2],
    }


def test_segments_drawn_shape() -> None:
    assert Segments([Normal(time=True), 0.0], [Integer(1, 6)]).sample(4, length=6, rng=1).shape == (
        4,
        6,
    )


def test_segments_drawn_same_seed() -> None:
    expr = Segments([Normal(time=True), 0.0], [Integer(1, 6)])
    assert torch.equal(expr.sample(4, length=6, rng=1), expr.sample(4, length=6, rng=1))


def test_segments_drawn_different_seeds() -> None:
    expr = Segments([Normal(time=True), 0.0], [Integer(1, 6)])
    assert not torch.equal(expr.sample(4, length=6, rng=1), expr.sample(4, length=6, rng=2))


def test_segments_drawn_config_round_trip() -> None:
    expr = Segments([Normal(time=True), 0.0], [Integer(1, 6)])
    resolved = type(expr).resolve(expr.to_config())
    assert torch.equal(resolved.sample(3, length=5, rng=1), expr.sample(3, length=5, rng=1))


def test_segments_incorrect_number_of_changepoints() -> None:
    with pytest.raises(ValueError, match=r"number of change points"):
        Segments([0.0, 1.0], [1, 2])


def test_segments_incorrect_components() -> None:
    with pytest.raises(TypeError, match=r"components"):
        Segments(1.0, [])


def test_segments_incorrect_changepoints() -> None:
    with pytest.raises(TypeError, match=r"changepoints"):
        Segments([1.0], 1)
