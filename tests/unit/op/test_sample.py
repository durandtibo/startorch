from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import torch
from coola.random import make_torch_generator

from startorch.core import Field, Op, Stream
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


def test_sample_passes_the_generator_of_the_stream() -> None:
    law = Mock(return_value=torch.ones(2))
    _sample(law, torch.full((2,), 3.0), Stream(1))
    assert law.call_args.kwargs["rng"].initial_seed() == Stream(1).torch("cpu").initial_seed()


def test_sample_draws_on_rate_device() -> None:
    law = Mock(side_effect=lambda rate, **_: torch.empty(rate.shape))
    stream = Mock(spec=Stream)
    _sample(law, torch.ones(2, device="meta"), stream)
    stream.torch.assert_called_once_with(torch.device("meta"))


@pytest.mark.parametrize("transformer", [SampleExponential(), SamplePoisson()])
@pytest.mark.parametrize("dtype", [torch.long, torch.float32, torch.float64])
def test_sample_transformer_default_dtype(transformer: Op, dtype: torch.dtype) -> None:
    assert transformer.apply(torch.ones(3, dtype=dtype)).dtype == torch.float32


@pytest.mark.parametrize(
    ("operation", "inputs", "output"),
    [
        (SampleExponential(), [Field("int", (3,), time=True)], Field("float", (3,), time=True)),
        (SamplePoisson(), [Field("int", (3,), time=True)], Field("float", (3,), time=True)),
    ],
)
def test_sample_infer(operation: Op, inputs: list[Field], output: Field) -> None:
    assert operation.infer(*inputs) == output
