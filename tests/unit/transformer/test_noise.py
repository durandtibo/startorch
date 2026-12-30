from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from startorch.transformer import Exponential, Poisson
from startorch.utils.seed import get_torch_generator

if TYPE_CHECKING:
    from startorch.transformer import TensorTransformer

############################################
#     Tests for the noise transformers     #
############################################


@pytest.mark.parametrize("transformer", [Exponential(), Poisson()])
def test_noise_transform_shape(transformer: TensorTransformer) -> None:
    assert transformer.transform(torch.ones(2, 3)).shape == (2, 3)


@pytest.mark.parametrize("transformer", [Exponential(), Poisson()])
def test_noise_transform_same_random_seed(transformer: TensorTransformer) -> None:
    rate = torch.full((4, 5), 3.0)
    assert torch.equal(
        transformer.transform(rate, rng=get_torch_generator(1)),
        transformer.transform(rate, rng=get_torch_generator(1)),
    )


@pytest.mark.parametrize("transformer", [Exponential(), Poisson()])
def test_noise_transform_different_random_seeds(transformer: TensorTransformer) -> None:
    rate = torch.full((4, 5), 3.0)
    assert not torch.equal(
        transformer.transform(rate, rng=get_torch_generator(1)),
        transformer.transform(rate, rng=get_torch_generator(2)),
    )
