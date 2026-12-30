from __future__ import annotations

import pytest
import torch

from startorch.random import poisson
from startorch.utils.seed import get_torch_generator

TOLERANCE = 0.05

##################################
#     Tests for rand_poisson     #
##################################


#############################
#     Tests for poisson     #
#############################


def test_poisson_shape_and_dtype() -> None:
    values = poisson(torch.ones(2, 3), rng=get_torch_generator(1))
    assert (values.shape, values.dtype) == ((2, 3), torch.float32)


def test_poisson_same_random_seed() -> None:
    rate = torch.full((10,), 3.0)
    assert torch.equal(
        poisson(rate, rng=get_torch_generator(1)), poisson(rate, rng=get_torch_generator(1))
    )


@pytest.mark.parametrize("rate", [0.0, -1.0])
def test_poisson_incorrect_rate(rate: float) -> None:
    with pytest.raises(ValueError, match=r"All the `rate` values have to be greater than 0"):
        poisson(torch.tensor([1.0, rate]))
