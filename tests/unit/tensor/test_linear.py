from __future__ import annotations

import math

import pytest
import torch

from startorch.sequence import Arange
from startorch.tensor import Linear

############################
#     Tests for Linear     #
############################


def test_linear_generate() -> None:
    generator = Linear(value=Arange(), slope=2.0, intercept=1.0)
    assert torch.equal(generator.generate((1, 3)), torch.tensor([[1.0, 3.0, 5.0]]))


@pytest.mark.parametrize("name", ["slope", "intercept"])
@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_linear_not_finite_parameter(name: str, value: float) -> None:
    kwargs = {"value": 1.0, "slope": 1.0, "intercept": 0.0}
    kwargs[name] = value
    with pytest.raises(ValueError, match=rf"`{name}` values have to be finite"):
        Linear(**kwargs)
