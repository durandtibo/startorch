from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.random import make_torch_generator

from startorch.sequence import (
    make_exponential_constant_time_diff,
    make_exponential_time_diff,
    make_poisson_constant_time_diff,
    make_poisson_time_diff,
    make_uniform_constant_time_diff,
    make_uniform_time,
    make_uniform_time_diff,
)

if TYPE_CHECKING:
    from collections.abc import Callable

FUNCTIONS = [
    make_exponential_constant_time_diff,
    make_exponential_time_diff,
    make_poisson_constant_time_diff,
    make_poisson_time_diff,
    make_uniform_constant_time_diff,
    make_uniform_time,
    make_uniform_time_diff,
]

#####################################
#     Tests for the time makers     #
#####################################


@pytest.mark.parametrize("func", FUNCTIONS)
def test_make_time_is_sorted(func: Callable) -> None:
    values = func().generate((4, 12, 1), rng=make_torch_generator(1))
    assert torch.all(values.diff(dim=1) >= 0)


@pytest.mark.parametrize(
    "func", [make_exponential_constant_time_diff, make_uniform_constant_time_diff]
)
def test_make_constant_time_diff(func: Callable) -> None:
    diff = func().generate((4, 12), rng=make_torch_generator(1)).diff(dim=1)
    assert torch.allclose(diff, diff[:, :1].expand_as(diff), atol=1e-5)


@pytest.mark.parametrize(
    "func",
    [make_uniform_constant_time_diff, make_uniform_time_diff, make_uniform_time],
)
def test_make_uniform_time_negative(func: Callable) -> None:
    with pytest.raises(ValueError, match=r"must be greater than or equal to 0"):
        func(-1.0, 1.0)
