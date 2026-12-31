from __future__ import annotations

import pytest
import torch

from startorch.core import Field
from startorch.op import Sort
from startorch.op.utils import (
    check_feature_size,
    check_value_and_mask,
    combine_fields,
    keep_time,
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


########################################
#     Tests for check_feature_size     #
########################################


@pytest.mark.parametrize("shape", [None, (), (None,), (4,), (2, 4)])
def test_check_feature_size_valid(shape: tuple | None) -> None:
    check_feature_size(Field(shape=shape), 4)


def test_check_feature_size_incorrect() -> None:
    with pytest.raises(ValueError, match=r"`inputs` has to have 4 features"):
        check_feature_size(Field(shape=(3,)), 4)


###############################
#     Tests for keep_time     #
###############################


@pytest.mark.parametrize(("shape", "time"), [((3,), True), ((), None), (None, None)])
def test_keep_time(shape: tuple | None, time: bool | None) -> None:
    assert keep_time(Field(shape=shape, time=True)) is time


####################################
#     Tests for combine_fields     #
####################################


@pytest.mark.parametrize(
    ("kinds", "kind"),
    [
        (("float", None), "float"),
        (("int", "float"), "float"),
        (("int", None), None),
        (("int", "bool"), "int"),
        (("bool", "bool"), "bool"),
    ],
)
def test_combine_fields_kind(kinds: tuple, kind: str | None) -> None:
    assert combine_fields([Field(kind) for kind in kinds]).kind == kind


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
