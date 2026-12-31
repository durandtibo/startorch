from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.core import Field, Stream
from startorch.op import BlockMissing, LabelNoise, MissingValues, Outliers, Quantize
from startorch.op.corruption import (
    _infer_flags,
    _sample_uniform,
    _validate_floating,
    _validate_floating_field,
    _validate_rate,
    _validate_value_and_mask,
)

if TYPE_CHECKING:
    from startorch.core import Op

####################################
#     Tests for _validate_rate     #
####################################


@pytest.mark.parametrize("rate", [0, 0.5, 1.0])
def test_validate_rate(rate: float) -> None:
    assert _validate_rate(rate) == float(rate)


@pytest.mark.parametrize("rate", [-0.1, 1.1, math.nan])
def test_validate_rate_incorrect_value(rate: float) -> None:
    with pytest.raises(ValueError, match=r"rate"):
        _validate_rate(rate)


def test_validate_rate_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"rate"):
        _validate_rate("0.5")


########################################
#     Tests for _validate_floating     #
########################################


def test_validate_floating() -> None:
    _validate_floating(torch.ones(2))


def test_validate_floating_incorrect() -> None:
    with pytest.raises(TypeError, match=r"have to have a floating data type"):
        _validate_floating(torch.ones(2, dtype=torch.long))


#####################################
#     Tests for _sample_uniform     #
#####################################


def test_sample_uniform() -> None:
    values = _sample_uniform((2, 3), torch.device("cpu"), Stream(1))
    expected = torch.rand(2, 3, generator=Stream(1).torch("cpu"))
    assert objects_are_equal(values, expected)


###################################
#     Tests for MissingValues     #
###################################


def test_missing_values_repr() -> None:
    assert str(MissingValues(0.1)).startswith("MissingValues(")


def test_missing_values_apply_all_missing() -> None:
    _out, missing = MissingValues(rate=1.0).apply(torch.ones(2, 3))
    assert objects_are_equal(missing, torch.ones(2, 3, dtype=torch.bool))


def test_missing_values_apply_none_missing() -> None:
    out, missing = MissingValues(rate=0.0).apply(torch.ones(2, 3))
    assert objects_are_equal(
        (out, missing), (torch.ones(2, 3), torch.zeros(2, 3, dtype=torch.bool))
    )


def test_missing_values_apply_mask_matches_nan() -> None:
    out, missing = MissingValues(rate=0.5).apply(torch.ones(10, 4), rng=make_torch_generator(1))
    assert objects_are_equal(out.isnan(), missing)


def test_missing_values_apply_rate() -> None:
    _out, missing = MissingValues(rate=0.3).apply(torch.ones(10000), rng=make_torch_generator(1))
    assert missing.float().mean().item() == pytest.approx(0.3, abs=0.02)


def test_missing_values_apply_does_not_change_data() -> None:
    data = {"x": torch.ones(2)}
    MissingValues(rate=1.0).apply(data["x"])
    assert objects_are_equal(data, {"x": torch.ones(2)})


def test_missing_values_apply_integer_value() -> None:
    with pytest.raises(TypeError, match=r"floating data type"):
        MissingValues(rate=0.1).apply(torch.ones(2, dtype=torch.long))


def test_missing_values_incorrect_rate() -> None:
    with pytest.raises(ValueError, match=r"rate"):
        MissingValues(rate=2.0)


##################################
#     Tests for BlockMissing     #
##################################


def test_block_missing_repr() -> None:
    assert str(BlockMissing(1, 2)).startswith("BlockMissing(")


def test_block_missing_apply_one_block() -> None:
    _out, missing = BlockMissing(num_blocks=1, length=3).apply(
        torch.ones(50, 10), rng=make_torch_generator(1)
    )
    assert missing.sum(dim=1).tolist() == [3] * 50


def test_block_missing_apply_block_is_an_interval() -> None:
    _out, missing = BlockMissing(num_blocks=1, length=4).apply(
        torch.ones(50, 10), rng=make_torch_generator(1)
    )
    # an interval has exactly one start: a True that does not follow a True
    mask = missing.long()
    starts = torch.diff(mask, dim=1, prepend=torch.zeros(50, 1, dtype=torch.long)) == 1
    assert starts.sum(dim=1).tolist() == [1] * 50


def test_block_missing_apply_reaches_both_ends() -> None:
    _out, missing = BlockMissing(num_blocks=1, length=2).apply(
        torch.ones(200, 5), rng=make_torch_generator(1)
    )
    assert missing.any(dim=0).tolist() == [True] * 5


def test_block_missing_apply_removes_all_the_features() -> None:
    _out, missing = BlockMissing(num_blocks=2, length=2).apply(
        torch.ones(4, 10, 3), rng=make_torch_generator(1)
    )
    assert objects_are_equal(missing, missing[..., :1].expand(4, 10, 3).clone())


def test_block_missing_apply_mask_matches_nan() -> None:
    out, missing = BlockMissing(num_blocks=2, length=2).apply(
        torch.ones(4, 10, 3), rng=make_torch_generator(1)
    )
    assert objects_are_equal(out.isnan(), missing)


@pytest.mark.parametrize("shape", [(0, 4), (3, 0), (2, 0, 3)])
def test_block_missing_apply_empty(shape: tuple[int, ...]) -> None:
    _out, missing = BlockMissing(num_blocks=1, length=2).apply(torch.ones(shape))
    assert missing.shape == shape


def test_block_missing_apply_no_block() -> None:
    out, _missing = BlockMissing(num_blocks=0, length=2).apply(torch.ones(2, 4))
    assert objects_are_equal(out, torch.ones(2, 4))


def test_block_missing_apply_does_not_change_data() -> None:
    data = {"x": torch.ones(2, 4)}
    BlockMissing(num_blocks=1, length=2).apply(data["x"])
    assert objects_are_equal(data, {"x": torch.ones(2, 4)})


def test_block_missing_apply_integer_value() -> None:
    with pytest.raises(TypeError, match=r"floating data type"):
        BlockMissing(1, 2).apply(torch.ones(2, 4, dtype=torch.long))


def test_block_missing_apply_one_dimension() -> None:
    with pytest.raises(ValueError, match=r"\(batch, seq, \*feature\)"):
        BlockMissing(1, 2).apply(torch.ones(4))


def test_block_missing_apply_length_too_long() -> None:
    with pytest.raises(ValueError, match=r"does not fit"):
        BlockMissing(1, 5).apply(torch.ones(2, 4))


@pytest.mark.parametrize(
    ("num_blocks", "length", "name"), [(-1, 1, "num_blocks"), (1, 0, "length")]
)
def test_block_missing_incorrect_value(num_blocks: int, length: int, name: str) -> None:
    with pytest.raises(ValueError, match=name):
        BlockMissing(num_blocks, length)


@pytest.mark.parametrize(
    ("num_blocks", "length", "name"), [(1.5, 1, "num_blocks"), (1, 1.5, "length")]
)
def test_block_missing_incorrect_type(num_blocks: float, length: float, name: str) -> None:
    with pytest.raises(TypeError, match=name):
        BlockMissing(num_blocks, length)


##############################
#     Tests for Outliers     #
##############################


def test_outliers_repr() -> None:
    assert str(Outliers(0.1, 5.0)).startswith("Outliers(")


def test_outliers_apply_magnitude() -> None:
    out, _outliers = Outliers(rate=1.0, scale=5.0).apply(
        torch.ones(1000), rng=make_torch_generator(1)
    )
    error = (out - 1.0).abs()
    assert torch.all((error >= 5.0) & (error <= 10.0))


def test_outliers_apply_both_signs() -> None:
    out, _outliers = Outliers(rate=1.0, scale=5.0).apply(
        torch.zeros(100), rng=make_torch_generator(1)
    )
    assert out.sign().unique().tolist() == [-1.0, 1.0]


def test_outliers_apply_only_masked_values_change() -> None:
    out, outliers = Outliers(rate=0.5, scale=5.0).apply(
        torch.ones(10, 4), rng=make_torch_generator(1)
    )
    assert objects_are_equal(out != 1.0, outliers)


def test_outliers_apply_rate_0() -> None:
    out, outliers = Outliers(rate=0.0, scale=5.0).apply(torch.ones(3))
    assert objects_are_equal((out, outliers), (torch.ones(3), torch.zeros(3, dtype=torch.bool)))


def test_outliers_apply_keeps_dtype() -> None:
    out, _outliers = Outliers(rate=1.0, scale=5.0).apply(torch.ones(3, dtype=torch.float64))
    assert out.dtype == torch.float64


def test_outliers_apply_does_not_change_data() -> None:
    data = {"x": torch.ones(3)}
    Outliers(rate=1.0, scale=5.0).apply(data["x"])
    assert objects_are_equal(data, {"x": torch.ones(3)})


def test_outliers_apply_integer_value() -> None:
    with pytest.raises(TypeError, match=r"floating data type"):
        Outliers(0.1, 1.0).apply(torch.ones(2, dtype=torch.long))


@pytest.mark.parametrize("scale", [-1.0, math.nan, math.inf])
def test_outliers_incorrect_scale(scale: float) -> None:
    with pytest.raises(ValueError, match=r"scale"):
        Outliers(0.1, scale)


def test_outliers_incorrect_rate() -> None:
    with pytest.raises(ValueError, match=r"rate"):
        Outliers(2.0, 1.0)


################################
#     Tests for LabelNoise     #
################################


def test_label_noise_repr() -> None:
    assert str(LabelNoise(3, 0.1)).startswith("LabelNoise(")


def test_label_noise_apply_rate_0() -> None:
    out, clean = LabelNoise(num_classes=3, rate=0.0).apply(torch.tensor([0, 1, 2]))
    assert objects_are_equal((out, clean), (torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2])))


def test_label_noise_apply_rate_1_changes_all() -> None:
    data = {"y": torch.arange(1000) % 5}
    out, clean = LabelNoise(num_classes=5, rate=1.0).apply(data["y"], rng=make_torch_generator(1))
    assert torch.all(out != clean)


def test_label_noise_apply_uses_all_the_other_classes() -> None:
    out, _clean = LabelNoise(num_classes=4, rate=1.0).apply(
        torch.zeros(1000, dtype=torch.long), rng=make_torch_generator(1)
    )
    assert out.unique().tolist() == [1, 2, 3]


def test_label_noise_apply_rate() -> None:
    out, _clean = LabelNoise(num_classes=4, rate=0.2).apply(
        torch.zeros(10000, dtype=torch.long), rng=make_torch_generator(1)
    )
    assert (out != 0).float().mean().item() == pytest.approx(0.2, abs=0.02)


def test_label_noise_apply_keeps_dtype() -> None:
    out, _clean = LabelNoise(num_classes=3, rate=1.0).apply(torch.zeros(3, dtype=torch.int32))
    assert out.dtype == torch.int32


def test_label_noise_clean_labels_are_a_copy() -> None:
    data = {"y": torch.zeros(3, dtype=torch.long)}
    _out, clean = LabelNoise(num_classes=2, rate=1.0).apply(data["y"])
    clean.add_(1)
    assert objects_are_equal(data["y"], torch.zeros(3, dtype=torch.long))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bool])
def test_label_noise_apply_not_integer(dtype: torch.dtype) -> None:
    with pytest.raises(TypeError, match=r"have to be integers"):
        LabelNoise(2, 0.5).apply(torch.zeros(2, dtype=dtype))


@pytest.mark.parametrize("label", [-1, 3])
def test_label_noise_apply_label_out_of_range(label: int) -> None:
    with pytest.raises(ValueError, match=r"have to be in \[0, 3\)"):
        LabelNoise(3, 0.5).apply(torch.tensor([label]))


def test_label_noise_apply_dtype_too_small() -> None:
    with pytest.raises(ValueError, match=r"cannot hold 200 classes"):
        LabelNoise(200, 0.5).apply(torch.zeros(2, dtype=torch.int8))


def test_label_noise_incorrect_num_classes() -> None:
    with pytest.raises(ValueError, match=r"num_classes"):
        LabelNoise(1, 0.5)


def test_label_noise_incorrect_num_classes_type() -> None:
    with pytest.raises(TypeError, match=r"num_classes"):
        LabelNoise(2.5, 0.5)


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


#############################################
#     Tests for the values and the mask     #
#############################################

MASK = torch.tensor([[True, True, False, False], [True, True, True, True]])


def test_block_missing_places_intervals_in_real_steps() -> None:
    mask = torch.arange(10).expand(100, 10) < 4
    _, missing = BlockMissing(num_blocks=1, length=3).apply(
        torch.ones(100, 10), mask, rng=make_torch_generator(1)
    )
    assert (missing & mask).sum(dim=1).tolist() == [3] * 100


def test_block_missing_short_sequence() -> None:
    mask = torch.tensor([[True, False, False, False]])
    _, missing = BlockMissing(num_blocks=1, length=3).apply(torch.ones(1, 4), mask)
    assert missing[0, 0]


def test_block_missing_incorrect_mask_shape() -> None:
    with pytest.raises(ValueError, match=r"has to have the shape \(batch_size, seq_len\)"):
        BlockMissing(1, 2).apply(torch.ones(2, 3), MASK)


def test_label_noise_ignores_padding_labels() -> None:
    labels = torch.tensor([[0, 1, -1, -1], [0, 0, 1, 1]])
    noisy, _ = LabelNoise(num_classes=2, rate=1.0).apply(labels, MASK)
    assert objects_are_equal(noisy, torch.tensor([[1, 0, -1, -1], [1, 1, 0, 0]]))


@pytest.mark.parametrize("operation", [BlockMissing(1, 2), LabelNoise(2, 0.5)])
def test_value_and_mask_incorrect_number_of_inputs(operation: Op) -> None:
    with pytest.raises(ValueError, match=r"optionally the padding mask"):
        operation.check_num_inputs(3)


@pytest.mark.parametrize("num_inputs", [1, 2])
def test_validate_value_and_mask(num_inputs: int) -> None:
    _validate_value_and_mask(Quantize(1.0), num_inputs)


@pytest.mark.parametrize("num_inputs", [0, 3])
def test_validate_value_and_mask_incorrect(num_inputs: int) -> None:
    with pytest.raises(ValueError, match=r"optionally the padding mask"):
        _validate_value_and_mask(Quantize(1.0), num_inputs)


###########################
#     Tests for infer     #
###########################

FLOAT = Field("float", (3,), time=True)
FLAGS = Field("bool", (3,), time=True)


@pytest.mark.parametrize("operation", [MissingValues(0.1), Outliers(0.1, 1.0), BlockMissing(1, 2)])
def test_flag_corruption_infer(operation: Op) -> None:
    assert operation.infer(FLOAT) == (FLOAT, FLAGS)


def test_label_noise_infer() -> None:
    assert LabelNoise(2, 0.5).infer(Field("int")) == (Field("int"), Field("int"))


def test_quantize_infer() -> None:
    assert Quantize(1.0).infer(FLOAT) == FLOAT


@pytest.mark.parametrize(
    "operation",
    [MissingValues(0.1), Outliers(0.1, 1.0), BlockMissing(1, 2), Quantize(1.0)],
)
def test_floating_corruption_infer_integers(operation: Op) -> None:
    with pytest.raises(TypeError, match=r"have to be floating"):
        operation.infer(Field("int"))


def test_label_noise_infer_floating() -> None:
    with pytest.raises(TypeError, match=r"have to be integers"):
        LabelNoise(2, 0.5).infer(Field("float"))


def test_block_missing_infer_without_time() -> None:
    with pytest.raises(ValueError, match=r"needs a time axis"):
        BlockMissing(1, 2).infer(Field("float", time=False))


def test_validate_floating_field() -> None:
    _validate_floating_field(Field())


def test_validate_floating_field_incorrect() -> None:
    with pytest.raises(TypeError, match=r"have to be floating"):
        _validate_floating_field(Field("bool"))


def test_infer_flags() -> None:
    assert _infer_flags(Field()) == (Field("float"), Field("bool"))
