from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.ops import Cumsum, IrregularSampling, Sort
from startorch.ops.time import _validate_time_axis

MASK = torch.tensor([[True, True, True, False], [True, True, False, False]])

############################
#     Tests for Cumsum     #
############################


def test_cumsum_apply() -> None:
    assert objects_are_equal(
        Cumsum().apply(torch.tensor([[1, 2, 3], [4, 5, 6]])),
        torch.tensor([[1, 3, 6], [4, 9, 15]]),
    )


def test_cumsum_apply_features() -> None:
    out = Cumsum().apply(torch.ones(2, 3, 4))
    assert objects_are_equal(out[:, -1], torch.full((2, 4), 3.0))


def test_cumsum_apply_one_dimension() -> None:
    with pytest.raises(ValueError, match=r"\(batch, seq, \*feature\)"):
        Cumsum().apply(torch.ones(3))


def test_cumsum_infer_booleans() -> None:
    assert Cumsum().infer(Var("bool", ())) == Var("int", ())


##########################
#     Tests for Sort     #
##########################


def test_sort_apply() -> None:
    assert objects_are_equal(
        Sort().apply(torch.tensor([[3, 1, 2], [4, 6, 5]])),
        torch.tensor([[1, 2, 3], [4, 5, 6]]),
    )


def test_sort_apply_descending() -> None:
    assert objects_are_equal(
        Sort(descending=True).apply(torch.tensor([[3, 1, 2]])), torch.tensor([[3, 2, 1]])
    )


def test_sort_apply_features_on_their_own() -> None:
    out = Sort().apply(torch.tensor([[[2, 1], [1, 2]]]))
    assert objects_are_equal(out, torch.tensor([[[1, 1], [2, 2]]]))


def test_sort_apply_mask() -> None:
    values = torch.tensor([[3, 2, 1, 0], [5, 4, 9, 0]])
    assert objects_are_equal(Sort().apply(values, MASK), torch.tensor([[1, 2, 3, 0], [4, 5, 9, 0]]))


def test_sort_apply_mask_descending() -> None:
    values = torch.tensor([[1, 2, 3, 9], [4, 5, 9, 0]])
    assert objects_are_equal(
        Sort(descending=True).apply(values, MASK), torch.tensor([[3, 2, 1, 9], [5, 4, 9, 0]])
    )


def test_sort_apply_mask_features() -> None:
    values = torch.tensor([[[2], [1], [0]]])
    out = Sort().apply(values, torch.tensor([[True, True, False]]))
    assert objects_are_equal(out, torch.tensor([[[1], [2], [0]]]))


def test_sort_apply_does_not_change_input() -> None:
    values = torch.tensor([[2, 1]])
    Sort().apply(values)
    assert objects_are_equal(values, torch.tensor([[2, 1]]))


def test_sort_apply_one_dimension() -> None:
    with pytest.raises(ValueError, match=r"\(batch, seq, \*feature\)"):
        Sort().apply(torch.ones(3))


def test_sort_incorrect_descending() -> None:
    with pytest.raises(TypeError, match=r"descending"):
        Sort(descending=1)


def test_sort_incorrect_number_of_inputs() -> None:
    with pytest.raises(ValueError, match=r"optionally the padding mask"):
        Sort().check_num_inputs(3)


def test_sort_infer() -> None:
    assert Sort().infer(Var("float", ())) == Var("float", ())


#########################################
#     Tests for _validate_time_axis     #
#########################################


def test_validate_time_axis() -> None:
    _validate_time_axis(torch.ones(2, 3))


@pytest.mark.parametrize("shape", [(), (3,)])
def test_validate_time_axis_incorrect(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"\(batch, seq, \*feature\)"):
        _validate_time_axis(torch.ones(shape))


def test_sort_infer_categories() -> None:
    assert Sort().infer(Var("int", (3,), categories=5)).categories == 5


def test_cumsum_over_time() -> None:
    assert Cumsum().over_time


def test_sort_over_time() -> None:
    assert Sort().over_time


def test_sort_takes_mask() -> None:
    assert Sort.takes_mask


#######################################
#     Tests for IrregularSampling     #
#######################################


def test_irregular_sampling_repr() -> None:
    assert repr(IrregularSampling(prob=0.25)) == "IrregularSampling(prob=0.25)"


def test_irregular_sampling_all_steps() -> None:
    assert objects_are_equal(
        IrregularSampling(prob=1.0).apply(torch.tensor([[5.0, 6.0]])),
        (torch.tensor([[5.0, 6.0]]), torch.tensor([[0, 1]]), torch.tensor([[True, True]])),
    )


def test_irregular_sampling_no_step() -> None:
    assert objects_are_equal(
        IrregularSampling(prob=0.0).apply(torch.tensor([[5.0, 6.0]])),
        (torch.tensor([[0.0, 0.0]]), torch.tensor([[0, 0]]), torch.tensor([[False, False]])),
    )


def test_irregular_sampling_values_match_steps() -> None:
    series = torch.arange(1, 41).reshape(2, 20)
    values, steps, mask = IrregularSampling().apply(series, rng=1)
    assert objects_are_equal(values[mask], series.gather(1, steps)[mask])


def test_irregular_sampling_steps_increase_before_padding() -> None:
    _, steps, mask = IrregularSampling().apply(torch.zeros(5, 30), rng=1)
    assert bool(((steps[:, 1:] > steps[:, :-1]) | ~mask[:, 1:]).all())


def test_irregular_sampling_mask_is_at_the_end() -> None:
    _, _, mask = IrregularSampling().apply(torch.zeros(5, 30), rng=1)
    assert bool((mask[:, :-1] | ~mask[:, 1:]).all())


def test_irregular_sampling_fraction() -> None:
    _, _, mask = IrregularSampling(prob=0.25).apply(torch.zeros(100, 200), rng=1)
    assert mask.float().mean().item() == pytest.approx(0.25, abs=0.01)


def test_irregular_sampling_features() -> None:
    values, steps, _ = IrregularSampling().apply(torch.ones(2, 5, 3), rng=1)
    assert (values.shape, steps.shape) == ((2, 5, 3), (2, 5))


def test_irregular_sampling_respects_padding_mask() -> None:
    padding = torch.tensor([[True, True, False, False]])
    _, steps, mask = IrregularSampling(prob=1.0).apply(torch.ones(1, 4), padding)
    assert objects_are_equal(
        (steps, mask),
        (torch.tensor([[0, 1, 0, 0]]), torch.tensor([[True, True, False, False]])),
    )


def test_irregular_sampling_does_not_mutate() -> None:
    series = torch.ones(2, 5)
    IrregularSampling().apply(series, rng=1)
    assert objects_are_equal(series, torch.ones(2, 5))


@pytest.mark.parametrize("prob", [-0.1, 1.1])
def test_irregular_sampling_incorrect_prob(prob: float) -> None:
    with pytest.raises(ValueError, match=r"prob"):
        IrregularSampling(prob=prob)


def test_irregular_sampling_incorrect_values() -> None:
    with pytest.raises(ValueError, match=r"shape \(batch, seq"):
        IrregularSampling().apply(torch.ones(3))


def test_irregular_sampling_full_mask() -> None:
    _, _, mask = IrregularSampling(prob=1.0).apply(torch.ones(1, 2), torch.tensor([[True, True]]))
    assert objects_are_equal(mask, torch.tensor([[True, True]]))
