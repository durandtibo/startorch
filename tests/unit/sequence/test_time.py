from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from startorch.sequence import (
    create_exponential_constant_time_diff,
    create_exponential_time_diff,
    create_poisson_constant_time_diff,
    create_poisson_time_diff,
    create_uniform_constant_time_diff,
    create_uniform_time,
    create_uniform_time_diff,
)
from startorch.utils.seed import get_torch_generator

if TYPE_CHECKING:
    from collections.abc import Callable

FUNCTIONS = [
    create_exponential_constant_time_diff,
    create_exponential_time_diff,
    create_poisson_constant_time_diff,
    create_poisson_time_diff,
    create_uniform_constant_time_diff,
    create_uniform_time,
    create_uniform_time_diff,
]

#####################################
#     Tests for the time makers     #
#####################################


@pytest.mark.parametrize("func", FUNCTIONS)
def test_create_time_is_sorted(func: Callable) -> None:
    values = func().generate((4, 12, 1), rng=get_torch_generator(1))
    assert torch.all(values.diff(dim=1) >= 0)


@pytest.mark.parametrize(
    "func", [create_exponential_constant_time_diff, create_uniform_constant_time_diff]
)
def test_create_constant_time_diff(func: Callable) -> None:
    diff = func().generate((4, 12), rng=get_torch_generator(1)).diff(dim=1)
    assert torch.allclose(diff, diff[:, :1].expand_as(diff), atol=1e-5)


@pytest.mark.parametrize(
    "func",
    [create_uniform_constant_time_diff, create_uniform_time_diff, create_uniform_time],
)
def test_create_uniform_time_negative(func: Callable) -> None:
    with pytest.raises(ValueError, match=r"must be greater than or equal to 0"):
        func(-1.0, 1.0)
