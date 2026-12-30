from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import torch
from coola.random import make_torch_generator

from startorch.transformer import SampleExponential, SamplePoisson
from startorch.transformer.noise import _sample

if TYPE_CHECKING:
    from startorch.transformer import TensorTransformer

############################################
#     Tests for the noise transformers     #
############################################


@pytest.mark.parametrize("transformer", [SampleExponential(), SamplePoisson()])
def test_noise_transform_shape(transformer: TensorTransformer) -> None:
    assert transformer.transform(torch.ones(2, 3)).shape == (2, 3)


@pytest.mark.parametrize("transformer", [SampleExponential(), SamplePoisson()])
def test_noise_transform_same_random_seed(transformer: TensorTransformer) -> None:
    rate = torch.full((4, 5), 3.0)
    assert torch.equal(
        transformer.transform(rate, rng=make_torch_generator(1)),
        transformer.transform(rate, rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize("transformer", [SampleExponential(), SamplePoisson()])
def test_noise_transform_different_random_seeds(transformer: TensorTransformer) -> None:
    rate = torch.full((4, 5), 3.0)
    assert not torch.equal(
        transformer.transform(rate, rng=make_torch_generator(1)),
        transformer.transform(rate, rng=make_torch_generator(2)),
    )


#############################
#     Tests for _sample     #
#############################


def test_sample_passes_rng() -> None:
    rng = make_torch_generator(1)
    law = Mock(return_value=torch.ones(2))
    _sample(law, torch.full((2,), 3.0), rng)
    assert law.call_args.kwargs == {"rng": rng}


def test_sample_draws_on_rate_device_without_rng() -> None:
    law = Mock(side_effect=lambda rate, **_: torch.empty(rate.shape))
    out = _sample(law, torch.ones(2, device="meta"), None)
    assert out.device.type == "meta"


@pytest.mark.parametrize("transformer", [SampleExponential(), SamplePoisson()])
@pytest.mark.parametrize("dtype", [torch.long, torch.float32, torch.float64])
def test_sample_transformer_default_dtype(
    transformer: TensorTransformer, dtype: torch.dtype
) -> None:
    assert transformer.transform(torch.ones(3, dtype=dtype)).dtype == torch.float32
