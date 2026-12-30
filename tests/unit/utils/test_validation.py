from __future__ import annotations

import math
from typing import Any

import pytest
import torch

from startorch.utils.validation import (
    check_feature_size,
    check_integer_ge,
    check_interval,
    check_num_examples,
    check_ordered,
    check_positive,
    check_same_shape,
    check_sequence_size,
    check_std,
)

########################################
#     Tests for check_feature_size     #
########################################


@pytest.mark.parametrize("value", [1, 2, 100])
def test_check_feature_size_valid(value: int) -> None:
    check_feature_size(value)


@pytest.mark.parametrize("value", [1.2, "abc", None, True, False])
def test_check_feature_size_incorrect_type(value: Any) -> None:
    with pytest.raises(
        TypeError, match=r"Incorrect type for feature_size. Expected an integer but received"
    ):
        check_feature_size(value)


@pytest.mark.parametrize("value", [0, -1])
@pytest.mark.parametrize("low", [1, 2])
def test_check_feature_size_incorrect_value(value: int, low: int) -> None:
    with pytest.raises(
        RuntimeError,
        match=f"Incorrect value for feature_size. Expected a value greater or equal to {low}",
    ):
        check_feature_size(value, low)


####################################
#     Tests for check_interval     #
####################################


@pytest.mark.parametrize("value", [0, 1, 1.2, 2, 2.9])
def test_check_interval_valid(value: int) -> None:
    check_interval(value, low=0.0, high=3.0, name="my_variable")


@pytest.mark.parametrize("value", [0, 1, 1e2, 1e10])
def test_check_interval_valid_positive(value: int) -> None:
    check_interval(value, low=0.0, high=math.inf, name="my_variable")


@pytest.mark.parametrize("value", [-1e-10, -1, -1e2, -1e10])
def test_check_interval_valid_negative(value: int) -> None:
    check_interval(value, low=-math.inf, high=0.0, name="my_variable")


@pytest.mark.parametrize("value", ["abc", None, True, False])
def test_check_interval_incorrect_type(value: Any) -> None:
    with pytest.raises(
        TypeError,
        match=r"Incorrect type for my_variable. Expected an integer or float but received",
    ):
        check_interval(value, low=0.0, high=3.0, name="my_variable")


@pytest.mark.parametrize("value", [-1, -0.01, 3, 4.2])
def test_check_interval_incorrect_value(value: int) -> None:
    with pytest.raises(
        RuntimeError, match=r"Incorrect value for my_variable. Expected a value in interval"
    ):
        check_interval(value, low=0.0, high=3.0, name="my_variable")


########################################
#     Tests for check_num_examples     #
########################################


@pytest.mark.parametrize("value", [1, 2, 100])
def test_check_num_examples_valid(value: int) -> None:
    check_num_examples(value)


@pytest.mark.parametrize("value", [1.2, "abc", None, True, False])
def test_check_num_examples_incorrect_type(value: Any) -> None:
    with pytest.raises(
        TypeError, match=r"Incorrect type for num_examples. Expected an integer but received"
    ):
        check_num_examples(value)


@pytest.mark.parametrize("value", [0, -1])
def test_check_num_examples_incorrect_value(value: int) -> None:
    with pytest.raises(
        RuntimeError,
        match=r"Incorrect value for num_examples. Expected a value greater or equal to 1",
    ):
        check_num_examples(value)


######################################
#     Tests for check_integer_ge     #
######################################


@pytest.mark.parametrize("value", [1, 2, 100])
def test_check_integer_ge_valid(value: int) -> None:
    check_integer_ge(value, low=0, name="feature_size")


@pytest.mark.parametrize("value", [1.2, "abc", None, True, False])
def test_check_integer_ge_incorrect_type(value: Any) -> None:
    with pytest.raises(
        TypeError, match=r"Incorrect type for feature_size. Expected an integer but received"
    ):
        check_integer_ge(value, low=0, name="feature_size")


@pytest.mark.parametrize("value", [-2, -1])
@pytest.mark.parametrize("low", [0, 1])
def test_check_integer_ge_incorrect_value(value: int, low: int) -> None:
    with pytest.raises(
        RuntimeError,
        match=f"Incorrect value for feature_size. Expected a value greater or equal to {low}",
    ):
        check_integer_ge(value, low=low, name="feature_size")


###############################
#     Tests for check_std     #
###############################


@pytest.mark.parametrize("value", [0, 0.0, 1, 1.2, 2])
def test_check_std_valid(value: int) -> None:
    check_std(value)


@pytest.mark.parametrize("value", ["abc", None, True, False])
def test_check_std_incorrect_type(value: Any) -> None:
    with pytest.raises(
        TypeError, match=r"Incorrect type for std. Expected an integer or float but received"
    ):
        check_std(value)


def test_check_std_incorrect_type_custom_name() -> None:
    with pytest.raises(
        TypeError,
        match=r"Incorrect type for noise_std. Expected an integer or float but received",
    ):
        check_std("-1", name="noise_std")


@pytest.mark.parametrize("value", [-1, -4.2])
def test_check_std_incorrect_value(value: int) -> None:
    with pytest.raises(
        RuntimeError, match=r"Incorrect value for std. Expected a value greater or equal to 0"
    ):
        check_std(value)


def test_check_std_incorrect_value_custom_name() -> None:
    with pytest.raises(
        RuntimeError, match=r"Incorrect value for noise_std. Expected a value greater or equal to 0"
    ):
        check_std(-1, name="noise_std")


####################################
#     Tests for check_positive     #
####################################


@pytest.mark.parametrize("value", [torch.tensor([1.0, 2.0]), torch.tensor([]), torch.tensor(1)])
def test_check_positive_valid(value: torch.Tensor) -> None:
    check_positive(value, name="scale")


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_check_positive_invalid(value: float) -> None:
    with pytest.raises(ValueError, match=r"All the `scale` values have to be greater than 0"):
        check_positive(torch.tensor([1.0, value]), name="scale")


###################################
#     Tests for check_ordered     #
###################################


def test_check_ordered_valid() -> None:
    check_ordered(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 3.0]), "low", "high")


def test_check_ordered_invalid() -> None:
    with pytest.raises(ValueError, match=r"`low` that is higher than its associated value"):
        check_ordered(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 1.0]), "low", "high")


######################################
#     Tests for check_same_shape     #
######################################


def test_check_same_shape_valid() -> None:
    check_same_shape(a=torch.zeros(2, 3), b=torch.ones(2, 3))


def test_check_same_shape_invalid() -> None:
    with pytest.raises(ValueError, match=r"Incorrect shapes.*a=torch.Size\(\[2\]\)"):
        check_same_shape(a=torch.zeros(2), b=torch.ones(3))


#########################################
#     Tests for check_sequence_size     #
#########################################


@pytest.mark.parametrize("size", [(4, 12), (4, 12, 3), (0, 0)])
def test_check_sequence_size_valid(size: tuple[int, ...]) -> None:
    check_sequence_size(size)


@pytest.mark.parametrize("size", [(), (4,)])
def test_check_sequence_size_invalid(size: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"at least 2 dimensions"):
        check_sequence_size(size)
