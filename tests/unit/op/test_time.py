from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Field, Var
from startorch.op import Cumsum, Sort
from startorch.op.time import _validate_time_axis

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
    assert Cumsum().infer(Field("bool", ())) == Field("int", (), time=True)


def test_cumsum_infer_without_time() -> None:
    with pytest.raises(ValueError, match=r"needs a time axis"):
        Cumsum().infer(Field("float", time=False))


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
    assert Sort().infer(Field("float", ())) == Field("float", (), time=True)


def test_sort_infer_without_time() -> None:
    with pytest.raises(ValueError, match=r"needs a time axis"):
        Sort().infer(Field("float", time=False))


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
    assert Sort().infer_categories(Var("int", (3,), categories=5)) == 5


def test_cumsum_over_time() -> None:
    assert Cumsum().over_time


def test_sort_over_time() -> None:
    assert Sort().over_time


def test_sort_takes_mask() -> None:
    assert Sort.takes_mask
