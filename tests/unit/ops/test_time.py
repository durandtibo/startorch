from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.core import Var
from startorch.ops import (
    Cumsum,
    FractionalIntegration,
    ObservedMask,
    ObservedSteps,
    ObservedValues,
    Sort,
)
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
    assert Cumsum().axis == "time"


def test_sort_over_time() -> None:
    assert Sort().axis == "time"


def test_sort_takes_mask() -> None:
    assert Sort.takes_mask


####################################
#     Tests for ObservedValues     #
####################################

OBSERVED = torch.tensor([[False, True, True], [True, False, False]])


def test_observed_values_apply() -> None:
    out = ObservedValues().apply(torch.tensor([[5, 6, 7], [1, 2, 3]]), OBSERVED)
    assert objects_are_equal(out, torch.tensor([[6, 7, 0], [1, 0, 0]]))


def test_observed_values_apply_features() -> None:
    value = torch.arange(6).reshape(1, 3, 2)
    out = ObservedValues().apply(value, OBSERVED[:1])
    assert objects_are_equal(out, torch.tensor([[[2, 3], [4, 5], [0, 0]]]))


def test_observed_values_apply_respects_padding_mask() -> None:
    mask = torch.tensor([[True, True, False]])
    out = ObservedValues().apply(torch.tensor([[5, 6, 7]]), torch.ones(1, 3), mask)
    assert objects_are_equal(out, torch.tensor([[5, 6, 0]]))


def test_observed_values_apply_does_not_change_data() -> None:
    value = torch.ones(2, 3)
    ObservedValues().apply(value, OBSERVED)
    assert objects_are_equal(value, torch.ones(2, 3))


def test_observed_values_apply_one_dimension() -> None:
    with pytest.raises(ValueError, match=r"shape \(batch, seq"):
        ObservedValues().apply(torch.ones(3), torch.ones(3))


def test_observed_values_over_time() -> None:
    assert ObservedValues().axis == "time"


def test_observed_values_infer() -> None:
    assert ObservedValues().infer(Var("int", (2,), categories=3), Var("bool")) == Var(
        "int", (2,), categories=3
    )


@pytest.mark.parametrize("num_inputs", [1, 4])
def test_observed_values_incorrect_number_of_inputs(num_inputs: int) -> None:
    with pytest.raises(ValueError, match=r"takes 2 or 3 inputs"):
        ObservedValues().check_num_inputs(num_inputs)


###################################
#     Tests for ObservedSteps     #
###################################


def test_observed_steps_apply() -> None:
    assert objects_are_equal(ObservedSteps().apply(OBSERVED), torch.tensor([[1, 2, 0], [0, 0, 0]]))


def test_observed_steps_apply_respects_padding_mask() -> None:
    mask = torch.tensor([[True, True, False]])
    out = ObservedSteps().apply(torch.ones(1, 3), mask)
    assert objects_are_equal(out, torch.tensor([[0, 1, 0]]))


def test_observed_steps_infer() -> None:
    assert ObservedSteps().infer(Var("bool")) == Var("int")


@pytest.mark.parametrize("num_inputs", [0, 3])
def test_observed_steps_incorrect_number_of_inputs(num_inputs: int) -> None:
    with pytest.raises(ValueError, match=r"takes 1 or 2 inputs"):
        ObservedSteps().check_num_inputs(num_inputs)


##################################
#     Tests for ObservedMask     #
##################################


def test_observed_mask_apply() -> None:
    assert objects_are_equal(
        ObservedMask().apply(OBSERVED),
        torch.tensor([[True, True, False], [True, False, False]]),
    )


def test_observed_mask_apply_full_padding_mask() -> None:
    out = ObservedMask().apply(torch.ones(1, 2), torch.tensor([[True, True]]))
    assert objects_are_equal(out, torch.tensor([[True, True]]))


def test_observed_mask_infer() -> None:
    assert ObservedMask().infer(Var("bool")) == Var("bool")


###########################################
#     Tests for FractionalIntegration     #
###########################################


@pytest.mark.parametrize(
    ("d", "expected"),
    [
        (0.0, [[1.0, 2.0, 3.0]]),
        (1.0, [[1.0, 3.0, 6.0]]),
        (-1.0, [[1.0, 1.0, 1.0]]),
        # weights 1, 0.5, 0.375
        (0.5, [[1.0, 2.5, 4.375]]),
    ],
)
def test_fractional_integration_apply(d: float, expected: list) -> None:
    series = torch.tensor([[1.0, 2.0, 3.0]])
    assert objects_are_allclose(FractionalIntegration(d).apply(series), torch.tensor(expected))


def test_fractional_integration_features() -> None:
    series = torch.tensor([[[1.0, 10.0], [1.0, 10.0]], [[2.0, 20.0], [2.0, 20.0]]])
    assert objects_are_equal(FractionalIntegration(1.0).apply(series), series.cumsum(dim=1))


def test_fractional_integration_int_values() -> None:
    output = FractionalIntegration(1.0).apply(torch.tensor([[1, 2]]))
    assert objects_are_equal(output, torch.tensor([[1.0, 3.0]]))


def test_fractional_integration_reads_only_the_past() -> None:
    series = torch.randn(3, 20, generator=torch.Generator().manual_seed(1))
    op = FractionalIntegration(0.4)
    assert objects_are_allclose(op.apply(series)[:, :10], op.apply(series[:, :10]))


@pytest.mark.parametrize("shape", [(0, 4), (2, 0)])
def test_fractional_integration_empty(shape: tuple) -> None:
    assert FractionalIntegration(0.4).apply(torch.zeros(shape)).shape == shape


def test_fractional_integration_infer() -> None:
    assert FractionalIntegration(0.4).infer(Var("int", (2,))) == Var("float", (2,))


def test_fractional_integration_incorrect_kind() -> None:
    with pytest.raises(TypeError, match=r"bool"):
        FractionalIntegration(0.4).infer(Var("bool"))


def test_fractional_integration_axis() -> None:
    assert FractionalIntegration(0.4, axis="row").axis == "row"


def test_fractional_integration_incorrect_d() -> None:
    with pytest.raises(ValueError, match=r"d"):
        FractionalIntegration(1.5)


############################
#     Tests for _order     #
############################


def test_order_moves_observed_steps_to_the_start() -> None:
    order, observed = ObservedSteps()._order([torch.tensor([[False, True, False, True]])])
    assert (order.tolist(), observed.tolist()) == (
        [[1, 3, 0, 2]],
        [[True, True, False, False]],
    )


def test_order_ignores_padded_steps() -> None:
    _, observed = ObservedSteps()._order(
        [torch.tensor([[True, True, True]]), torch.tensor([[True, True, False]])]
    )
    assert observed.tolist() == [[True, True, False]]


def test_cumsum_invert() -> None:
    source, log_abs_det = Cumsum().invert(torch.tensor([[1.0, 3.0, 6.0]]), [None])
    assert (source.tolist(), log_abs_det.item()) == ([[1.0, 2.0, 3.0]], 0.0)


def test_cumsum_invert_does_not_modify_the_output() -> None:
    output = torch.tensor([[1.0, 3.0]])
    Cumsum().invert(output, [None])
    assert output.tolist() == [[1.0, 3.0]]
