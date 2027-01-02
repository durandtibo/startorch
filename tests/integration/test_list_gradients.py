r"""Check that the gradients of lists of tensors reach the samples."""

from __future__ import annotations

import pytest
import torch

from startorch import Model
from startorch.laws import Normal
from startorch.processes import AutoRegressive


@pytest.mark.parametrize(
    "make",
    [
        lambda value: AutoRegressive([value, 0.1]),
        lambda value: Normal(mean=[value, value], shape=(2,)) @ torch.ones(2),
    ],
    ids=["autoregressive", "normal"],
)
def test_gradient_of_a_list_of_tensors(make: object) -> None:
    value = torch.tensor(0.5, requires_grad=True)
    expr = make(value)
    sizes = {"time": 4} if isinstance(expr, AutoRegressive) else {}
    Model({"x": expr}).sample(5, rng=1, sizes=sizes)["x"].sum().backward()
    assert value.grad != 0
