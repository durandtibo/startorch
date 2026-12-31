from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator
from typing_extensions import override

from startorch.transformer import (
    BlockMissing,
    LabelNoise,
    MissingValues,
    Outliers,
    Quantize,
)
from startorch.transformer.corruption import (
    _Corruption,
    _find_real_steps,
    _sample_uniform,
    _validate_floating,
    _validate_rate,
)

if TYPE_CHECKING:
    from startorch.core import Stream


class _Double(_Corruption):
    @override
    def _corrupt(
        self, value: torch.Tensor, *, real: torch.Tensor | None, stream: Stream
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return value * 2, value if self._extra_key is not None else None


#################################
#     Tests for _Corruption     #
#################################


def test_corruption_transform() -> None:
    data = {"a": torch.ones(2), "b": torch.zeros(2)}
    out = _Double("a", extra_key="c", exist_ok=False).transform(data)
    assert objects_are_equal(
        out, {"a": torch.full((2,), 2.0), "b": torch.zeros(2), "c": torch.ones(2)}
    )


def test_corruption_transform_without_extra_key() -> None:
    out = _Double("a", extra_key=None, exist_ok=False).transform({"a": torch.ones(2)})
    assert objects_are_equal(out, {"a": torch.full((2,), 2.0)})


def test_corruption_transform_does_not_change_data() -> None:
    data = {"a": torch.ones(2)}
    _Double("a", extra_key="c", exist_ok=False).transform(data)
    assert objects_are_equal(data, {"a": torch.ones(2)})


def test_corruption_transform_missing_key() -> None:
    with pytest.raises(KeyError, match=r"Missing key: a"):
        _Double("a", extra_key=None, exist_ok=False).transform({})


def test_corruption_transform_existing_extra_key() -> None:
    transformer = _Double("a", extra_key="b", exist_ok=False)
    with pytest.raises(KeyError, match=r"Key b already exists"):
        transformer.transform({"a": torch.ones(2), "b": torch.ones(2)})


def test_corruption_transform_exist_ok() -> None:
    out = _Double("a", extra_key="b", exist_ok=True).transform(
        {"a": torch.ones(2), "b": torch.zeros(2)}
    )
    assert objects_are_equal(out["b"], torch.ones(2))


def test_corruption_incorrect_exist_ok() -> None:
    with pytest.raises(TypeError, match=r"exist_ok must be"):
        _Double("a", extra_key=None, exist_ok=1)


def test_corruption_extra_key_equal_to_key() -> None:
    with pytest.raises(ValueError, match=r"has to differ"):
        _Double("a", extra_key="a", exist_ok=True)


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
    _validate_floating(torch.ones(2), "a")


def test_validate_floating_incorrect() -> None:
    with pytest.raises(TypeError, match=r"'a' has to have a floating data type"):
        _validate_floating(torch.ones(2, dtype=torch.long), "a")


#####################################
#     Tests for _sample_uniform     #
#####################################


def test_sample_uniform() -> None:
    values = _sample_uniform((2, 3), torch.ones(1), make_torch_generator(1))
    assert objects_are_equal(values, torch.rand(2, 3, generator=make_torch_generator(1)))


def test_sample_uniform_global_rng() -> None:
    torch.manual_seed(1)
    values = _sample_uniform((3,), torch.ones(1), None)
    torch.manual_seed(1)
    assert objects_are_equal(values, torch.rand(3))


###################################
#     Tests for MissingValues     #
###################################


def test_missing_values_repr() -> None:
    assert str(MissingValues("x", 0.1)).startswith("MissingValues(")


def test_missing_values_transform_all_missing() -> None:
    out = MissingValues("x", rate=1.0).transform({"x": torch.ones(2, 3)})
    assert objects_are_equal(out["x_missing"], torch.ones(2, 3, dtype=torch.bool))


def test_missing_values_transform_none_missing() -> None:
    out = MissingValues("x", rate=0.0).transform({"x": torch.ones(2, 3)})
    assert objects_are_equal(
        out, {"x": torch.ones(2, 3), "x_missing": torch.zeros(2, 3, dtype=torch.bool)}
    )


def test_missing_values_transform_mask_matches_nan() -> None:
    out = MissingValues("x", rate=0.5).transform(
        {"x": torch.ones(10, 4)}, rng=make_torch_generator(1)
    )
    assert objects_are_equal(out["x"].isnan(), out["x_missing"])


def test_missing_values_transform_rate() -> None:
    out = MissingValues("x", rate=0.3).transform(
        {"x": torch.ones(10000)}, rng=make_torch_generator(1)
    )
    assert out["x_missing"].float().mean().item() == pytest.approx(0.3, abs=0.02)


def test_missing_values_transform_mask_key() -> None:
    out = MissingValues("x", rate=0.0, mask_key="m").transform({"x": torch.ones(2)})
    assert list(out) == ["x", "m"]


def test_missing_values_transform_does_not_change_data() -> None:
    data = {"x": torch.ones(2)}
    MissingValues("x", rate=1.0).transform(data)
    assert objects_are_equal(data, {"x": torch.ones(2)})


def test_missing_values_transform_integer_value() -> None:
    with pytest.raises(TypeError, match=r"floating data type"):
        MissingValues("x", rate=0.1).transform({"x": torch.ones(2, dtype=torch.long)})


def test_missing_values_incorrect_rate() -> None:
    with pytest.raises(ValueError, match=r"rate"):
        MissingValues("x", rate=2.0)


##################################
#     Tests for BlockMissing     #
##################################


def test_block_missing_repr() -> None:
    assert str(BlockMissing("x", 1, 2)).startswith("BlockMissing(")


def test_block_missing_transform_one_block() -> None:
    out = BlockMissing("x", num_blocks=1, length=3).transform(
        {"x": torch.ones(50, 10)}, rng=make_torch_generator(1)
    )
    assert out["x_missing"].sum(dim=1).tolist() == [3] * 50


def test_block_missing_transform_block_is_an_interval() -> None:
    out = BlockMissing("x", num_blocks=1, length=4).transform(
        {"x": torch.ones(50, 10)}, rng=make_torch_generator(1)
    )
    # an interval has exactly one start: a True that does not follow a True
    mask = out["x_missing"].long()
    starts = torch.diff(mask, dim=1, prepend=torch.zeros(50, 1, dtype=torch.long)) == 1
    assert starts.sum(dim=1).tolist() == [1] * 50


def test_block_missing_transform_reaches_both_ends() -> None:
    out = BlockMissing("x", num_blocks=1, length=2).transform(
        {"x": torch.ones(200, 5)}, rng=make_torch_generator(1)
    )
    assert out["x_missing"].any(dim=0).tolist() == [True] * 5


def test_block_missing_transform_removes_all_the_features() -> None:
    out = BlockMissing("x", num_blocks=2, length=2).transform(
        {"x": torch.ones(4, 10, 3)}, rng=make_torch_generator(1)
    )
    assert objects_are_equal(out["x_missing"], out["x_missing"][..., :1].expand(4, 10, 3).clone())


def test_block_missing_transform_mask_matches_nan() -> None:
    out = BlockMissing("x", num_blocks=2, length=2).transform(
        {"x": torch.ones(4, 10, 3)}, rng=make_torch_generator(1)
    )
    assert objects_are_equal(out["x"].isnan(), out["x_missing"])


@pytest.mark.parametrize("shape", [(0, 4), (3, 0), (2, 0, 3)])
def test_block_missing_transform_empty(shape: tuple[int, ...]) -> None:
    out = BlockMissing("x", num_blocks=1, length=2).transform({"x": torch.ones(shape)})
    assert out["x_missing"].shape == shape


def test_block_missing_transform_no_block() -> None:
    out = BlockMissing("x", num_blocks=0, length=2).transform({"x": torch.ones(2, 4)})
    assert objects_are_equal(out["x"], torch.ones(2, 4))


def test_block_missing_transform_does_not_change_data() -> None:
    data = {"x": torch.ones(2, 4)}
    BlockMissing("x", num_blocks=1, length=2).transform(data)
    assert objects_are_equal(data, {"x": torch.ones(2, 4)})


def test_block_missing_transform_integer_value() -> None:
    with pytest.raises(TypeError, match=r"floating data type"):
        BlockMissing("x", 1, 2).transform({"x": torch.ones(2, 4, dtype=torch.long)})


def test_block_missing_transform_one_dimension() -> None:
    with pytest.raises(ValueError, match=r"\(batch, seq, \*feature\)"):
        BlockMissing("x", 1, 2).transform({"x": torch.ones(4)})


def test_block_missing_transform_length_too_long() -> None:
    with pytest.raises(ValueError, match=r"does not fit"):
        BlockMissing("x", 1, 5).transform({"x": torch.ones(2, 4)})


@pytest.mark.parametrize(
    ("num_blocks", "length", "name"), [(-1, 1, "num_blocks"), (1, 0, "length")]
)
def test_block_missing_incorrect_value(num_blocks: int, length: int, name: str) -> None:
    with pytest.raises(ValueError, match=name):
        BlockMissing("x", num_blocks, length)


@pytest.mark.parametrize(
    ("num_blocks", "length", "name"), [(1.5, 1, "num_blocks"), (1, 1.5, "length")]
)
def test_block_missing_incorrect_type(num_blocks: float, length: float, name: str) -> None:
    with pytest.raises(TypeError, match=name):
        BlockMissing("x", num_blocks, length)


##############################
#     Tests for Outliers     #
##############################


def test_outliers_repr() -> None:
    assert str(Outliers("x", 0.1, 5.0)).startswith("Outliers(")


def test_outliers_transform_magnitude() -> None:
    out = Outliers("x", rate=1.0, scale=5.0).transform(
        {"x": torch.ones(1000)}, rng=make_torch_generator(1)
    )
    error = (out["x"] - 1.0).abs()
    assert torch.all((error >= 5.0) & (error <= 10.0))


def test_outliers_transform_both_signs() -> None:
    out = Outliers("x", rate=1.0, scale=5.0).transform(
        {"x": torch.zeros(100)}, rng=make_torch_generator(1)
    )
    assert out["x"].sign().unique().tolist() == [-1.0, 1.0]


def test_outliers_transform_only_masked_values_change() -> None:
    out = Outliers("x", rate=0.5, scale=5.0).transform(
        {"x": torch.ones(10, 4)}, rng=make_torch_generator(1)
    )
    assert objects_are_equal(out["x"] != 1.0, out["x_outlier"])


def test_outliers_transform_rate_0() -> None:
    out = Outliers("x", rate=0.0, scale=5.0).transform({"x": torch.ones(3)})
    assert objects_are_equal(
        out, {"x": torch.ones(3), "x_outlier": torch.zeros(3, dtype=torch.bool)}
    )


def test_outliers_transform_keeps_dtype() -> None:
    out = Outliers("x", rate=1.0, scale=5.0).transform({"x": torch.ones(3, dtype=torch.float64)})
    assert out["x"].dtype == torch.float64


def test_outliers_transform_does_not_change_data() -> None:
    data = {"x": torch.ones(3)}
    Outliers("x", rate=1.0, scale=5.0).transform(data)
    assert objects_are_equal(data, {"x": torch.ones(3)})


def test_outliers_transform_integer_value() -> None:
    with pytest.raises(TypeError, match=r"floating data type"):
        Outliers("x", 0.1, 1.0).transform({"x": torch.ones(2, dtype=torch.long)})


@pytest.mark.parametrize("scale", [-1.0, math.nan, math.inf])
def test_outliers_incorrect_scale(scale: float) -> None:
    with pytest.raises(ValueError, match=r"scale"):
        Outliers("x", 0.1, scale)


def test_outliers_incorrect_rate() -> None:
    with pytest.raises(ValueError, match=r"rate"):
        Outliers("x", 2.0, 1.0)


################################
#     Tests for LabelNoise     #
################################


def test_label_noise_repr() -> None:
    assert str(LabelNoise("y", 3, 0.1)).startswith("LabelNoise(")


def test_label_noise_transform_rate_0() -> None:
    out = LabelNoise("y", num_classes=3, rate=0.0).transform({"y": torch.tensor([0, 1, 2])})
    assert objects_are_equal(
        out, {"y": torch.tensor([0, 1, 2]), "y_clean": torch.tensor([0, 1, 2])}
    )


def test_label_noise_transform_rate_1_changes_all() -> None:
    data = {"y": torch.arange(1000) % 5}
    out = LabelNoise("y", num_classes=5, rate=1.0).transform(data, rng=make_torch_generator(1))
    assert torch.all(out["y"] != out["y_clean"])


def test_label_noise_transform_uses_all_the_other_classes() -> None:
    out = LabelNoise("y", num_classes=4, rate=1.0).transform(
        {"y": torch.zeros(1000, dtype=torch.long)}, rng=make_torch_generator(1)
    )
    assert out["y"].unique().tolist() == [1, 2, 3]


def test_label_noise_transform_rate() -> None:
    out = LabelNoise("y", num_classes=4, rate=0.2).transform(
        {"y": torch.zeros(10000, dtype=torch.long)}, rng=make_torch_generator(1)
    )
    assert (out["y"] != 0).float().mean().item() == pytest.approx(0.2, abs=0.02)


def test_label_noise_transform_keeps_dtype() -> None:
    out = LabelNoise("y", num_classes=3, rate=1.0).transform(
        {"y": torch.zeros(3, dtype=torch.int32)}
    )
    assert out["y"].dtype == torch.int32


def test_label_noise_clean_labels_are_a_copy() -> None:
    data = {"y": torch.zeros(3, dtype=torch.long)}
    out = LabelNoise("y", num_classes=2, rate=1.0).transform(data)
    out["y_clean"].add_(1)
    assert objects_are_equal(data["y"], torch.zeros(3, dtype=torch.long))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bool])
def test_label_noise_transform_not_integer(dtype: torch.dtype) -> None:
    with pytest.raises(TypeError, match=r"has to be integers"):
        LabelNoise("y", 2, 0.5).transform({"y": torch.zeros(2, dtype=dtype)})


@pytest.mark.parametrize("label", [-1, 3])
def test_label_noise_transform_label_out_of_range(label: int) -> None:
    with pytest.raises(ValueError, match=r"have to be in \[0, 3\)"):
        LabelNoise("y", 3, 0.5).transform({"y": torch.tensor([label])})


def test_label_noise_transform_dtype_too_small() -> None:
    with pytest.raises(ValueError, match=r"cannot hold 200 classes"):
        LabelNoise("y", 200, 0.5).transform({"y": torch.zeros(2, dtype=torch.int8)})


def test_label_noise_incorrect_num_classes() -> None:
    with pytest.raises(ValueError, match=r"num_classes"):
        LabelNoise("y", 1, 0.5)


def test_label_noise_incorrect_num_classes_type() -> None:
    with pytest.raises(TypeError, match=r"num_classes"):
        LabelNoise("y", 2.5, 0.5)


##############################
#     Tests for Quantize     #
##############################


def test_quantize_repr() -> None:
    assert str(Quantize("x", 0.5)).startswith("Quantize(")


def test_quantize_transform() -> None:
    out = Quantize("x", step=0.5).transform({"x": torch.tensor([-0.6, 0.1, 0.4, 1.3])})
    assert objects_are_equal(out, {"x": torch.tensor([-0.5, 0.0, 0.5, 1.5])})


def test_quantize_transform_halves_to_even() -> None:
    out = Quantize("x", step=1.0).transform({"x": torch.tensor([0.5, 1.5, 2.5])})
    assert objects_are_equal(out["x"], torch.tensor([0.0, 2.0, 2.0]))


def test_quantize_transform_empty() -> None:
    assert Quantize("x", step=1.0).transform({"x": torch.ones(0)})["x"].shape == (0,)


def test_quantize_transform_keeps_nan() -> None:
    out = Quantize("x", step=1.0).transform({"x": torch.tensor([math.nan])})
    assert out["x"].isnan().all()


def test_quantize_transform_does_not_change_data() -> None:
    data = {"x": torch.tensor([0.4])}
    Quantize("x", step=1.0).transform(data)
    assert objects_are_equal(data, {"x": torch.tensor([0.4])})


def test_quantize_transform_integer_value() -> None:
    with pytest.raises(TypeError, match=r"floating data type"):
        Quantize("x", 1.0).transform({"x": torch.ones(2, dtype=torch.long)})


@pytest.mark.parametrize("step", [0.0, -1.0, math.nan, math.inf])
def test_quantize_incorrect_step(step: float) -> None:
    with pytest.raises(ValueError, match=r"step"):
        Quantize("x", step)


def test_quantize_incorrect_step_type() -> None:
    with pytest.raises(TypeError, match=r"step"):
        Quantize("x", "1")


###################################
#     Tests for padding masks     #
###################################

MASK = torch.tensor([[True, True, False, False], [True, True, True, True]])


def test_corruption_extra_key_is_the_padding_mask() -> None:
    with pytest.raises(ValueError, match=r"reserved for the padding mask"):
        MissingValues("x", 0.5, mask_key="mask")


def test_find_real_steps() -> None:
    real = _find_real_steps({"x": torch.ones(2, 4, 3), "mask": MASK}, "x")
    assert objects_are_equal(real, MASK.view(2, 4, 1))


@pytest.mark.parametrize(
    ("data", "key"),
    [
        ({"x": torch.ones(2, 4)}, "x"),
        ({"x": torch.ones(2), "mask": MASK}, "x"),
        ({"mask": MASK}, "mask"),
    ],
)
def test_find_real_steps_none(data: dict, key: str) -> None:
    assert _find_real_steps(data, key) is None


def test_find_real_steps_does_not_modify_data() -> None:
    data = {"x": torch.ones(2, 3), "mask": MASK}
    with pytest.raises(ValueError, match=r"has to have the shape"):
        _find_real_steps(data, "x")
    assert objects_are_equal(data, {"x": torch.ones(2, 3), "mask": MASK})


@pytest.mark.parametrize(
    ("value", "mask"),
    [
        (torch.ones(2, 3), MASK),
        (torch.ones(3, 4), MASK),
        (torch.ones(2, 4), MASK.view(2, 4, 1)),
        (torch.ones(2), MASK[0]),
    ],
)
def test_find_real_steps_incorrect_mask_shape(value: torch.Tensor, mask: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"has to have the shape \(batch_size, seq_len\)"):
        _find_real_steps({"x": value, "mask": mask}, "x")


def test_missing_values_transform_incorrect_mask_shape() -> None:
    with pytest.raises(ValueError, match=r"has to have the shape \(batch_size, seq_len\)"):
        MissingValues("x", rate=1.0).transform({"x": torch.ones(2, 3), "mask": MASK})


def test_find_real_steps_not_boolean() -> None:
    with pytest.raises(TypeError, match=r"has to be boolean"):
        _find_real_steps({"x": torch.ones(2, 4), "mask": MASK.long()}, "x")


def test_missing_values_transform_keeps_padding() -> None:
    out = MissingValues("x", rate=1.0).transform({"x": torch.ones(2, 4), "mask": MASK})
    assert objects_are_equal(out["x_missing"], MASK)


def test_outliers_transform_keeps_padding() -> None:
    out = Outliers("x", rate=1.0, scale=5.0).transform({"x": torch.zeros(2, 4, 3), "mask": MASK})
    assert objects_are_equal(out["x"] != 0, MASK.view(2, 4, 1).expand(2, 4, 3).clone())


def test_quantize_transform_keeps_padding() -> None:
    out = Quantize("x", step=1.0).transform({"x": torch.full((2, 4), 0.4), "mask": MASK})
    assert objects_are_equal(out["x"] == 0.4, ~MASK)


def test_block_missing_transform_places_intervals_in_real_steps() -> None:
    mask = torch.arange(10).expand(100, 10) < 4
    out = BlockMissing("x", num_blocks=1, length=3).transform(
        {"x": torch.ones(100, 10), "mask": mask}, rng=make_torch_generator(1)
    )
    assert out["x_missing"].sum(dim=1).tolist() == [3] * 100


def test_block_missing_transform_short_sequence() -> None:
    mask = torch.tensor([[True, False, False, False]])
    out = BlockMissing("x", num_blocks=1, length=3).transform({"x": torch.ones(1, 4), "mask": mask})
    assert objects_are_equal(out["x_missing"], mask)


def test_label_noise_transform_ignores_padding_labels() -> None:
    labels = torch.tensor([[0, 1, -1, -1], [0, 0, 1, 1]])
    out = LabelNoise("y", num_classes=2, rate=1.0).transform({"y": labels, "mask": MASK})
    assert objects_are_equal(out["y"], torch.tensor([[1, 0, -1, -1], [1, 1, 0, 0]]))


def test_corruption_out_keys() -> None:
    assert MissingValues("a", rate=0.5, mask_key="m").out_keys(("a",)) == ("a", "m")


def test_corruption_out_keys_without_extra_key() -> None:
    transformer = Quantize("a", step=0.5)
    assert transformer.out_keys(("a", "b")) == ("a", "b")


def test_corruption_out_keys_missing_key() -> None:
    with pytest.raises(KeyError, match=r"Missing key: a"):
        MissingValues("a", rate=0.5).out_keys(("b",))
