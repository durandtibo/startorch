from __future__ import annotations

from typing import Any

import pytest
import torch

from startorch.sequence import AutoRegressive
from startorch.tensor import Full

####################################
#     Tests for AutoRegressive     #
####################################


def make(**kwargs: Any) -> AutoRegressive:
    parameters = {
        "value": 1.0,
        "coefficient": 1.0,
        "noise": 0.0,
        "order": 2,
        "max_abs_value": 100.0,
        "warmup": 0,
    }
    parameters.update(kwargs)
    return AutoRegressive(**parameters)


def test_auto_regressive_generate() -> None:
    values = make().generate((1, 5))
    assert torch.equal(values, torch.tensor([[1.0, 1.0, 2.0, 3.0, 5.0]]))


def test_auto_regressive_generate_clamps() -> None:
    values = make(max_abs_value=2.5).generate((1, 5))
    assert torch.equal(values, torch.tensor([[1.0, 1.0, 2.0, 2.5, 2.5]]))


def test_auto_regressive_generate_warmup() -> None:
    values = make(warmup=1).generate((1, 3))
    assert torch.equal(values, torch.tensor([[2.0, 3.0, 5.0]]))


@pytest.mark.parametrize("order", [0, -1])
def test_auto_regressive_incorrect_constant_order(order: int) -> None:
    with pytest.raises(ValueError, match=r"All the `order` values have to be greater than 0"):
        make(order=order)


def test_auto_regressive_incorrect_sampled_order() -> None:
    generator = make(order=Full(0.5))
    with pytest.raises(ValueError, match=r"All the `order` values have to be greater than 0"):
        generator.generate((2, 4))


def test_auto_regressive_incorrect_max_abs_value() -> None:
    with pytest.raises(ValueError, match=r"`max_abs_value` has to be positive"):
        make(max_abs_value=0.0)


def test_auto_regressive_incorrect_warmup() -> None:
    with pytest.raises(ValueError, match=r"warmup has to be positive or zero"):
        make(warmup=-1)
