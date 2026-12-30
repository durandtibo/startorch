from __future__ import annotations

import pytest
import torch

from startorch.tensor import Full, Uniform
from startorch.tensor.uniform import _check_constant_range, _check_integer_range

###########################################
#     Tests for _check_constant_range     #
###########################################


@pytest.mark.parametrize(("low", "high"), [(Full(1.0), Full(1.0)), (Uniform(2.0, 3.0), Full(1.0))])
def test_check_constant_range_valid(low: Full, high: Full) -> None:
    _check_constant_range(low, high)


def test_check_constant_range_invalid() -> None:
    with pytest.raises(ValueError, match=r"`low` that is higher than"):
        _check_constant_range(Full(2.0), Full(1.0))


##########################################
#     Tests for _check_integer_range     #
##########################################


def test_check_integer_range_valid() -> None:
    _check_integer_range(torch.tensor([0, 1]), torch.tensor([1, 2]))


def test_check_integer_range_invalid() -> None:
    with pytest.raises(ValueError, match=r"All the `low` values have to be lower than"):
        _check_integer_range(torch.tensor([0, 2]), torch.tensor([1, 2]))
