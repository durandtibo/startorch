from __future__ import annotations

import pytest
import torch

from startorch.core import Var
from startorch.ops import Sort
from startorch.ops.utils import (
    check_categories,
    check_feature_size,
    check_kind,
    check_value_and_mask,
    validate_has_dimension,
)

############################################
#     Tests for validate_has_dimension     #
############################################


@pytest.mark.parametrize("size", [(1,), (0,), (2, 3)])
def test_validate_has_dimension(size: tuple[int, ...]) -> None:
    validate_has_dimension(torch.ones(size))


def test_validate_has_dimension_scalar() -> None:
    with pytest.raises(ValueError, match=r"at least 1 dimension"):
        validate_has_dimension(torch.tensor(1.0))


######################################
#     Tests for check_categories     #
######################################


@pytest.mark.parametrize("categories", [None, 1, 4])
def test_check_categories_valid(categories: int | None) -> None:
    check_categories(Var("int", categories=categories), 4)


def test_check_categories_incorrect() -> None:
    with pytest.raises(ValueError, match=r"at most 4 categories \(received 5\)"):
        check_categories(Var("int", categories=5), 4)


########################################
#     Tests for check_feature_size     #
########################################


@pytest.mark.parametrize("shape", [(4,), (2, 4)])
def test_check_feature_size_valid(shape: tuple) -> None:
    check_feature_size(Var("float", shape), 4)


def test_check_feature_size_incorrect() -> None:
    with pytest.raises(ValueError, match=r"`inputs` has to have 4 features"):
        check_feature_size(Var("float", (3,)), 4)


###############################
#     Tests for keep_time     #
###############################


####


##########################################
#     Tests for check_value_and_mask     #
##########################################


@pytest.mark.parametrize("num_inputs", [1, 2])
def test_check_value_and_mask(num_inputs: int) -> None:
    check_value_and_mask(Sort(), num_inputs)


@pytest.mark.parametrize("num_inputs", [0, 3])
def test_check_value_and_mask_incorrect(num_inputs: int) -> None:
    with pytest.raises(ValueError, match=r"optionally the padding mask"):
        check_value_and_mask(Sort(), num_inputs)


################################
#     Tests for check_kind     #
################################


def test_check_kind_valid() -> None:
    check_kind(Sort(), Var("int"), ("float", "int"))


def test_check_kind_incorrect() -> None:
    with pytest.raises(
        TypeError, match=r"Sort does not support values of kind 'bool' \(supported: 'float'\)"
    ):
        check_kind(Sort(), Var("bool"), ("float",))
