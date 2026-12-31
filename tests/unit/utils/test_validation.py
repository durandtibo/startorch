from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from startorch.utils.validation import (
    resolve_dtype,
    validate_all_finite,
    validate_finite_width,
    validate_integer,
    validate_ndim,
    validate_noise_std,
    validate_ordered,
    validate_positive,
    validate_probability,
    validate_same_shape,
    validate_size,
    validate_stationary,
)

#########################################
#     Tests for validate_all_finite     #
#########################################


@pytest.mark.parametrize("value", [[], [0.0], [-1.0, 1e30]])
def test_validate_all_finite_valid(value: list[float]) -> None:
    validate_all_finite(torch.tensor(value), "mean")


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_validate_all_finite_invalid(value: float) -> None:
    with pytest.raises(ValueError, match=r"All the `mean` values have to be finite"):
        validate_all_finite(torch.tensor([1.0, value]), "mean")


######################################
#     Tests for validate_integer     #
######################################


@pytest.mark.parametrize(
    "value", [torch.tensor([1, 2]), torch.tensor([1.0, -2.0]), torch.tensor([])]
)
def test_validate_integer_valid(value: torch.Tensor) -> None:
    validate_integer(value, "period")


def test_validate_integer_low_valid() -> None:
    validate_integer(torch.tensor([1, 2]), "period", low=1)


@pytest.mark.parametrize("value", [torch.tensor([0, 2]), torch.tensor([0.0])])
def test_validate_integer_low_invalid(value: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"`period` values have to be greater or equal to 1"):
        validate_integer(value, "period", low=1)


def test_validate_integer_fraction() -> None:
    with pytest.raises(ValueError, match=r"`period` values have to be integers"):
        validate_integer(torch.tensor([2.7]), "period")


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_validate_integer_not_finite(value: float) -> None:
    with pytest.raises(ValueError, match=r"`period` values have to be finite"):
        validate_integer(torch.tensor([value]), "period")


######################################
#     Tests for validate_ordered     #
######################################


def test_validate_ordered_valid() -> None:
    validate_ordered(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 3.0]), "low", "high")


def test_validate_ordered_invalid() -> None:
    with pytest.raises(ValueError, match=r"`low` that is higher than its associated value"):
        validate_ordered(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 1.0]), "low", "high")


@pytest.mark.parametrize(("low", "high"), [(math.nan, 1.0), (0.0, math.nan)])
def test_validate_ordered_nan(low: float, high: float) -> None:
    with pytest.raises(ValueError, match=r"values cannot be nan"):
        validate_ordered(torch.tensor([low]), torch.tensor([high]), "low", "high")


#######################################
#     Tests for validate_positive     #
#######################################


@pytest.mark.parametrize("value", [torch.tensor([1.0, 2.0]), torch.tensor([]), torch.tensor(1)])
def test_validate_positive_valid(value: torch.Tensor) -> None:
    validate_positive(value, name="scale")


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_validate_positive_invalid(value: float) -> None:
    with pytest.raises(ValueError, match=r"All the `scale` values have to be greater than 0"):
        validate_positive(torch.tensor([1.0, value]), name="scale")


def test_validate_positive_nan() -> None:
    with pytest.raises(ValueError, match=r"have to be greater than 0"):
        validate_positive(torch.tensor([math.nan]), "std")


#########################################
#     Tests for validate_same_shape     #
#########################################


def test_validate_same_shape_valid() -> None:
    validate_same_shape(a=torch.zeros(2, 3), b=torch.ones(2, 3))


def test_validate_same_shape_invalid() -> None:
    with pytest.raises(ValueError, match=r"Incorrect shapes.*a=torch.Size\(\[2\]\)"):
        validate_same_shape(a=torch.zeros(2), b=torch.ones(3))


###################################
#     Tests for validate_size     #
###################################


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ((), ()),
        ((2, 3), (2, 3)),
        ([2, 3], (2, 3)),
        (torch.Size([0, 3]), (0, 3)),
        ((np.int64(2),), (2,)),
    ],
)
def test_validate_size_valid(size: object, expected: tuple[int, ...]) -> None:
    assert validate_size(size) == expected


def test_validate_size_returns_python_integers() -> None:
    assert type(validate_size((np.int64(2),))[0]) is int


@pytest.mark.parametrize("size", [4, "ab", None, np.array([2, 3]), torch.tensor([2, 3])])
def test_validate_size_not_a_tuple(size: object) -> None:
    with pytest.raises(TypeError, match=r"`size` has to be a tuple or a list"):
        validate_size(size)


@pytest.mark.parametrize("size", [(2.0,), (True,), (np.bool_(True),), ("2",), (torch.tensor(2),)])
def test_validate_size_not_integer(size: tuple[object, ...]) -> None:
    with pytest.raises(TypeError, match=r"All the `size` dimensions have to be integers"):
        validate_size(size)


@pytest.mark.parametrize("size", [(-1,), (2, -1), (0, -3)])
def test_validate_size_negative(size: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"All the `size` dimensions have to be non-negative"):
        validate_size(size)


@pytest.mark.parametrize("size", [(4, 12), (4, 12, 3), (0, 0)])
def test_validate_size_min_ndim_valid(size: tuple[int, ...]) -> None:
    assert validate_size(size, min_ndim=2) == size


@pytest.mark.parametrize("size", [(), (4,)])
def test_validate_size_min_ndim_invalid(size: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"`size` has to have at least 2 dimension"):
        validate_size(size, min_ndim=2)


def test_validate_size_name() -> None:
    with pytest.raises(ValueError, match=r"`feature_size`"):
        validate_size((-1,), name="feature_size")


###################################
#     Tests for resolve_dtype     #
###################################


@pytest.mark.parametrize("dtype", [torch.float64, "float64", "double"])
def test_resolve_dtype(dtype: object) -> None:
    assert resolve_dtype(dtype) == torch.float64


@pytest.mark.parametrize("dtype", ["abc", "nn", 1, None])
def test_resolve_dtype_incorrect(dtype: object) -> None:
    with pytest.raises(TypeError, match=r"Incorrect data type"):
        resolve_dtype(dtype)


###################################
#     Tests for validate_ndim     #
###################################


def test_validate_ndim_valid() -> None:
    validate_ndim(torch.ones(2, 3), 2, "centers")


@pytest.mark.parametrize("value", [torch.ones(()), torch.ones(2), torch.ones(1, 1, 1)])
def test_validate_ndim_invalid(value: torch.Tensor) -> None:
    with pytest.raises(ValueError, match=r"`centers` has to be a 2D tensor"):
        validate_ndim(value, 2, "centers")


########################################
#     Tests for validate_noise_std     #
########################################


@pytest.mark.parametrize("noise_std", [0, 1.5, np.float32(2.0)])
def test_validate_noise_std(noise_std: float) -> None:
    out = validate_noise_std(noise_std)
    assert type(out) is float


@pytest.mark.parametrize("noise_std", [-1.0, float("nan"), float("inf")])
def test_validate_noise_std_incorrect_value(noise_std: float) -> None:
    with pytest.raises(ValueError, match=r"noise_std must be"):
        validate_noise_std(noise_std)


def test_validate_noise_std_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"noise_std"):
        validate_noise_std("a")


###########################################
#     Tests for validate_finite_width     #
###########################################


@pytest.mark.parametrize(("low", "high"), [(0.0, 1.0), (1.0, 1.0), (0.0, 3e38), ([], [])])
def test_validate_finite_width(low: float | list, high: float | list) -> None:
    validate_finite_width(torch.tensor(low), torch.tensor(high), "low", "high")


@pytest.mark.parametrize(
    ("low", "high"), [(-3e38, 3e38), (0.0, math.inf), (math.nan, 0.0), ([0.0, -3e38], [1.0, 3e38])]
)
def test_validate_finite_width_incorrect(low: float | list, high: float | list) -> None:
    with pytest.raises(ValueError, match=r"All the `high - low` values have to be finite"):
        validate_finite_width(torch.tensor(low), torch.tensor(high), "low", "high")


##########################################
#     Tests for validate_probability     #
##########################################


@pytest.mark.parametrize("value", [[], [0.0], [0.5, 1.0]])
def test_validate_probability_valid(value: list[float]) -> None:
    validate_probability(torch.tensor(value), "prob")


@pytest.mark.parametrize("value", [-0.1, 1.1, math.nan, math.inf])
def test_validate_probability_invalid(value: float) -> None:
    with pytest.raises(ValueError, match=r"All the `prob` values have to be in \[0, 1\]"):
        validate_probability(torch.tensor([0.5, value]), "prob")


#########################################
#     Tests for validate_stationary     #
#########################################


@pytest.mark.parametrize(
    "matrix",
    [
        [[0.5]],
        [[-0.99]],
        [[0.5, 0.4], [0.0, 0.5]],
        [[0.0, 100.0], [0.0, 0.0]],
        [[0.999]],
    ],
)
def test_validate_stationary(matrix: list[list[float]]) -> None:
    validate_stationary(torch.tensor(matrix), "coefficients")


def test_validate_stationary_empty() -> None:
    validate_stationary(torch.zeros(0, 0), "coefficients")


@pytest.mark.parametrize(
    "matrix",
    [
        [[1.0]],
        [[-1.0]],
        [[3.0]],
        [[0.5, 0.5], [1.0, 0.0]],
        [[2.0, -1.0], [1.0, 0.0]],
        [[0.0, -1.0], [1.0, 0.0]],
    ],
)
def test_validate_stationary_incorrect(matrix: list[list[float]]) -> None:
    with pytest.raises(ValueError, match=r"`coefficients` have to give a stationary process"):
        validate_stationary(torch.tensor(matrix), "coefficients")


def test_validate_size_max_ndim() -> None:
    validate_size((2, 3), max_ndim=2)


def test_validate_size_too_many_dimensions() -> None:
    with pytest.raises(ValueError, match=r"at most 1 dimension"):
        validate_size((2, 3), max_ndim=1)
