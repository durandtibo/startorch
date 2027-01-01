from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.ops import AddOutliers, BlockMask, CleanLabels, Quantize, SetMissing, ShiftLabels
from startorch.ops.corruption import _validate_floating, _validate_floating_var

if TYPE_CHECKING:
    from startorch.core import Op

########################################
#     Tests for _validate_floating     #
########################################


def test_validate_floating() -> None:
    _validate_floating(torch.ones(2))


def test_validate_floating_incorrect() -> None:
    with pytest.raises(TypeError, match=r"have to have a floating data type"):
        _validate_floating(torch.ones(2, dtype=torch.long))


################################
#     Tests for SetMissing     #
################################


def test_set_missing_apply() -> None:
    out = SetMissing().apply(torch.tensor([1.0, 2.0]), torch.tensor([True, False]))
    assert objects_are_equal(out, torch.tensor([math.nan, 2.0]), equal_nan=True)


def test_set_missing_apply_integer_flags() -> None:
    out = SetMissing().apply(torch.tensor([1.0, 2.0]), torch.tensor([0, 1]))
    assert objects_are_equal(out, torch.tensor([1.0, math.nan]), equal_nan=True)


def test_set_missing_apply_does_not_change_data() -> None:
    data = torch.ones(2)
    SetMissing().apply(data, torch.tensor([True, True]))
    assert objects_are_equal(data, torch.ones(2))


def test_set_missing_apply_integer_value() -> None:
    with pytest.raises(TypeError, match=r"floating data type"):
        SetMissing().apply(torch.ones(2, dtype=torch.long), torch.tensor([True, False]))


#################################
#     Tests for AddOutliers     #
#################################


def test_add_outliers_apply() -> None:
    out = AddOutliers(scale=10.0).apply(
        torch.ones(3),
        torch.tensor([True, True, False]),
        torch.tensor([0.0, 0.5, 0.5]),
        torch.tensor([0, 1, 1]),
    )
    assert objects_are_equal(out, torch.tensor([11.0, -14.0, 1.0]))


def test_add_outliers_apply_keeps_dtype() -> None:
    value = torch.ones(3, dtype=torch.float64)
    out = AddOutliers(scale=5.0).apply(value, value > 0, torch.zeros(3), torch.zeros(3))
    assert out.dtype == torch.float64


def test_add_outliers_apply_does_not_change_data() -> None:
    data = torch.ones(3)
    AddOutliers(scale=5.0).apply(data, data > 0, torch.zeros(3), torch.zeros(3))
    assert objects_are_equal(data, torch.ones(3))


def test_add_outliers_apply_integer_value() -> None:
    value = torch.ones(2, dtype=torch.long)
    with pytest.raises(TypeError, match=r"floating data type"):
        AddOutliers(1.0).apply(value, value, value, value)


@pytest.mark.parametrize("scale", [-1.0, math.nan, math.inf])
def test_add_outliers_incorrect_scale(scale: float) -> None:
    with pytest.raises(ValueError, match=r"scale"):
        AddOutliers(scale)


###############################
#     Tests for BlockMask     #
###############################


def test_block_mask_apply_positions() -> None:
    uniform = torch.tensor([[0.0], [0.5], [0.99]])
    out = BlockMask(num_blocks=1, length=2).apply(torch.ones(3, 4), uniform)
    expected = torch.tensor(
        [[True, True, False, False], [False, True, True, False], [False, False, True, True]]
    )
    assert objects_are_equal(out, expected)


def test_block_mask_apply_overlapping_blocks() -> None:
    out = BlockMask(num_blocks=2, length=2).apply(torch.ones(1, 4), torch.zeros(1, 2))
    assert objects_are_equal(out, torch.tensor([[True, True, False, False]]))


def test_block_mask_apply_flags_all_the_features() -> None:
    out = BlockMask(num_blocks=1, length=1).apply(torch.ones(1, 2, 3), torch.zeros(1, 1))
    assert objects_are_equal(out, torch.tensor([[[True] * 3, [False] * 3]]))


@pytest.mark.parametrize("shape", [(0, 4), (3, 0), (2, 0, 3)])
def test_block_mask_apply_empty(shape: tuple[int, ...]) -> None:
    uniform = torch.zeros(shape[0], 1)
    assert BlockMask(num_blocks=1, length=2).apply(torch.ones(shape), uniform).shape == shape


def test_block_mask_apply_no_block() -> None:
    out = BlockMask(num_blocks=0, length=2).apply(torch.ones(2, 4), torch.zeros(2, 0))
    assert objects_are_equal(out, torch.zeros(2, 4, dtype=torch.bool))


def test_block_mask_apply_places_intervals_in_real_steps() -> None:
    mask = torch.arange(6).expand(1, 6) < 4
    out = BlockMask(num_blocks=1, length=3).apply(torch.ones(1, 6), torch.tensor([[0.99]]), mask)
    assert objects_are_equal(out, torch.tensor([[False, True, True, True, False, False]]))


def test_block_mask_apply_short_sequence() -> None:
    mask = torch.tensor([[True, False, False, False]])
    out = BlockMask(num_blocks=1, length=3).apply(torch.ones(1, 4), torch.tensor([[0.99]]), mask)
    assert objects_are_equal(out, torch.tensor([[True, True, True, False]]))


def test_block_mask_apply_one_dimension() -> None:
    with pytest.raises(ValueError, match=r"\(batch, seq, \*feature\)"):
        BlockMask(1, 2).apply(torch.ones(4), torch.zeros(4, 1))


def test_block_mask_apply_length_too_long() -> None:
    with pytest.raises(ValueError, match=r"does not fit"):
        BlockMask(1, 5).apply(torch.ones(2, 4), torch.zeros(2, 1))


def test_block_mask_apply_incorrect_mask_shape() -> None:
    with pytest.raises(ValueError, match=r"has to have the shape \(batch_size, seq_len\)"):
        BlockMask(1, 2).apply(torch.ones(2, 3), torch.zeros(2, 1), torch.ones(2, 4) > 0)


def test_block_mask_over_time() -> None:
    assert BlockMask(1, 2).axis == "time"


@pytest.mark.parametrize("num_inputs", [1, 4])
def test_block_mask_incorrect_number_of_inputs(num_inputs: int) -> None:
    with pytest.raises(ValueError, match=r"takes 2 or 3 inputs"):
        BlockMask(1, 2).check_num_inputs(num_inputs)


@pytest.mark.parametrize(
    ("num_blocks", "length", "name"), [(-1, 1, "num_blocks"), (1, 0, "length")]
)
def test_block_mask_incorrect_value(num_blocks: int, length: int, name: str) -> None:
    with pytest.raises(ValueError, match=name):
        BlockMask(num_blocks, length)


@pytest.mark.parametrize(
    ("num_blocks", "length", "name"), [(1.5, 1, "num_blocks"), (1, 1.5, "length")]
)
def test_block_mask_incorrect_type(num_blocks: float, length: float, name: str) -> None:
    with pytest.raises(TypeError, match=name):
        BlockMask(num_blocks, length)


#################################
#     Tests for ShiftLabels     #
#################################


def test_shift_labels_apply() -> None:
    out = ShiftLabels(num_classes=4).apply(
        torch.tensor([0, 3, 2]), torch.tensor([True, True, False]), torch.tensor([0.99, 0.0, 0.5])
    )
    assert objects_are_equal(out, torch.tensor([3, 0, 2]))


def test_shift_labels_apply_uses_all_the_other_classes() -> None:
    labels = torch.zeros(3, dtype=torch.long)
    out = ShiftLabels(num_classes=4).apply(labels, labels == 0, torch.tensor([0.0, 0.5, 0.9]))
    assert objects_are_equal(out, torch.tensor([1, 2, 3]))


def test_shift_labels_apply_keeps_dtype() -> None:
    labels = torch.zeros(3, dtype=torch.int32)
    out = ShiftLabels(num_classes=3).apply(labels, labels == 0, torch.zeros(3))
    assert out.dtype == torch.int32


def test_shift_labels_ignores_padding_labels() -> None:
    labels = torch.tensor([[0, 1, -1]])
    mask = torch.tensor([[True, True, False]])
    out = ShiftLabels(num_classes=2).apply(labels, torch.ones(1, 3), torch.zeros(1, 3), mask)
    assert objects_are_equal(out, torch.tensor([[1, 0, -1]]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bool])
def test_shift_labels_apply_not_integer(dtype: torch.dtype) -> None:
    labels = torch.zeros(2, dtype=dtype)
    with pytest.raises(TypeError, match=r"have to be integers"):
        ShiftLabels(2).apply(labels, labels, labels)


@pytest.mark.parametrize("label", [-1, 3])
def test_shift_labels_apply_label_out_of_range(label: int) -> None:
    labels = torch.tensor([label])
    with pytest.raises(ValueError, match=r"have to be in \[0, 3\)"):
        ShiftLabels(3).apply(labels, labels, torch.zeros(1))


def test_shift_labels_apply_dtype_too_small() -> None:
    labels = torch.zeros(2, dtype=torch.int8)
    with pytest.raises(ValueError, match=r"cannot hold 200 classes"):
        ShiftLabels(200).apply(labels, labels, torch.zeros(2))


@pytest.mark.parametrize("num_inputs", [2, 5])
def test_shift_labels_incorrect_number_of_inputs(num_inputs: int) -> None:
    with pytest.raises(ValueError, match=r"takes 3 or 4 inputs"):
        ShiftLabels(2).check_num_inputs(num_inputs)


def test_shift_labels_infer_too_many_categories() -> None:
    with pytest.raises(ValueError, match=r"at most 2 categories"):
        ShiftLabels(num_classes=2).infer(Var("int", categories=3))


def test_shift_labels_incorrect_num_classes() -> None:
    with pytest.raises(ValueError, match=r"num_classes"):
        ShiftLabels(1)


def test_shift_labels_incorrect_num_classes_type() -> None:
    with pytest.raises(TypeError, match=r"num_classes"):
        ShiftLabels(2.5)


#################################
#     Tests for CleanLabels     #
#################################


def test_clean_labels_apply_is_a_copy() -> None:
    data = torch.zeros(3, dtype=torch.long)
    CleanLabels(num_classes=2).apply(data).add_(1)
    assert objects_are_equal(data, torch.zeros(3, dtype=torch.long))


def test_clean_labels_infer() -> None:
    assert CleanLabels(3).infer(Var("int")) == Var("int", categories=3)


def test_clean_labels_infer_too_many_categories() -> None:
    with pytest.raises(ValueError, match=r"at most 2 categories"):
        CleanLabels(2).infer(Var("int", categories=3))


def test_clean_labels_infer_floating() -> None:
    with pytest.raises(TypeError, match=r"have to be integers"):
        CleanLabels(2).infer(Var("float"))


def test_clean_labels_incorrect_num_classes() -> None:
    with pytest.raises(ValueError, match=r"num_classes"):
        CleanLabels(1)


def test_clean_labels_incorrect_num_classes_type() -> None:
    with pytest.raises(TypeError, match=r"num_classes"):
        CleanLabels(2.5)


##############################
#     Tests for Quantize     #
##############################


def test_quantize_repr() -> None:
    assert str(Quantize(0.5)).startswith("Quantize(")


def test_quantize_apply() -> None:
    out = Quantize(step=0.5).apply(torch.tensor([-0.6, 0.1, 0.4, 1.3]))
    assert objects_are_equal(out, torch.tensor([-0.5, 0.0, 0.5, 1.5]))


def test_quantize_apply_halves_to_even() -> None:
    out = Quantize(step=1.0).apply(torch.tensor([0.5, 1.5, 2.5]))
    assert objects_are_equal(out, torch.tensor([0.0, 2.0, 2.0]))


def test_quantize_apply_empty() -> None:
    assert Quantize(step=1.0).apply(torch.ones(0)).shape == (0,)


def test_quantize_apply_keeps_nan() -> None:
    out = Quantize(step=1.0).apply(torch.tensor([math.nan]))
    assert out.isnan().all()


def test_quantize_apply_does_not_change_data() -> None:
    data = {"x": torch.tensor([0.4])}
    Quantize(step=1.0).apply(data["x"])
    assert objects_are_equal(data, {"x": torch.tensor([0.4])})


def test_quantize_apply_integer_value() -> None:
    with pytest.raises(TypeError, match=r"floating data type"):
        Quantize(1.0).apply(torch.ones(2, dtype=torch.long))


@pytest.mark.parametrize("step", [0.0, -1.0, math.nan, math.inf])
def test_quantize_incorrect_step(step: float) -> None:
    with pytest.raises(ValueError, match=r"step"):
        Quantize(step)


def test_quantize_incorrect_step_type() -> None:
    with pytest.raises(TypeError, match=r"step"):
        Quantize("1")


###########################
#     Tests for infer     #
###########################

FLOAT = Var("float", (3,))


@pytest.mark.parametrize(
    "operation", [SetMissing(), AddOutliers(1.0)], ids=["set_missing", "add_outliers"]
)
def test_flag_corruption_infer(operation: Op) -> None:
    assert operation.infer(FLOAT, Var("bool", (3,))) == FLOAT


def test_block_mask_infer() -> None:
    assert BlockMask(1, 2).infer(FLOAT, Var("float", (1,))) == Var("bool", (3,))


def test_shift_labels_infer() -> None:
    assert ShiftLabels(2).infer(Var("int")) == Var("int", categories=2)


def test_quantize_infer() -> None:
    assert Quantize(1.0).infer(FLOAT) == FLOAT


@pytest.mark.parametrize(
    "operation",
    [SetMissing(), AddOutliers(1.0), Quantize(1.0)],
    ids=["set_missing", "add_outliers", "quantize"],
)
def test_floating_corruption_infer_integers(operation: Op) -> None:
    with pytest.raises(TypeError, match=r"have to be floating"):
        operation.infer(Var("int"))


def test_shift_labels_infer_floating() -> None:
    with pytest.raises(TypeError, match=r"have to be integers"):
        ShiftLabels(2).infer(Var("float"))


def test_validate_floating_var_incorrect() -> None:
    with pytest.raises(TypeError, match=r"have to be floating"):
        _validate_floating_var(Var("bool"))
