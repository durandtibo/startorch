from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import torch
from coola.random import make_torch_generator

from startorch.op import SampleExponential, SamplePoisson
from startorch.op.sample import _sample

if TYPE_CHECKING:
    from startorch.core import Op

############################################
#     Tests for the noise transformers     #
############################################


@pytest.mark.parametrize("transformer", [SampleExponential(), SamplePoisson()])
def test_noise_transform_shape(transformer: Op) -> None:
    assert transformer.apply(torch.ones(2, 3)).shape == (2, 3)


@pytest.mark.parametrize("transformer", [SampleExponential(), SamplePoisson()])
def test_noise_transform_same_random_seed(transformer: Op) -> None:
    rate = torch.full((4, 5), 3.0)
    assert torch.equal(
        transformer.apply(rate, rng=make_torch_generator(1)),
        transformer.apply(rate, rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize("transformer", [SampleExponential(), SamplePoisson()])
def test_noise_transform_different_random_seeds(transformer: Op) -> None:
    rate = torch.full((4, 5), 3.0)
    assert not torch.equal(
        transformer.apply(rate, rng=make_torch_generator(1)),
        transformer.apply(rate, rng=make_torch_generator(2)),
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
def test_sample_transformer_default_dtype(transformer: Op, dtype: torch.dtype) -> None:
    assert transformer.apply(torch.ones(3, dtype=dtype)).dtype == torch.float32
