from __future__ import annotations

import pytest
import torch
from coola.random import make_torch_generator

from startorch.tensor import Beta, Uniform

##########################
#     Tests for Beta     #
##########################


def test_beta_repr() -> None:
    assert repr(Beta(2.0, 5.0)) == "Beta(alpha=2.0, beta=5.0)"


@pytest.mark.parametrize("size", [(4,), (2, 3, 1), (0, 3)])
def test_beta_generate_shape(size: tuple[int, ...]) -> None:
    assert Beta().generate(size).shape == size


def test_beta_generate_range() -> None:
    values = Beta(0.5, 0.5).generate((1000,), rng=make_torch_generator(1))
    assert torch.all((values >= 0) & (values <= 1))


def test_beta_generate_parameter_generators() -> None:
    values = Beta(Uniform(1.0, 2.0), Uniform(1.0, 2.0)).generate((10,), rng=make_torch_generator(1))
    assert torch.all((values >= 0) & (values <= 1))


@pytest.mark.parametrize("name", ["alpha", "beta"])
def test_beta_incorrect_parameter(name: str) -> None:
    with pytest.raises(ValueError, match=rf"All the `{name}` values have to be greater than 0"):
        Beta(**{name: 0.0})


@pytest.mark.parametrize("name", ["alpha", "beta"])
def test_beta_incorrect_sampled_parameter(name: str) -> None:
    generator = Beta(**{name: Uniform(-2.0, -1.0)})
    with pytest.raises(ValueError, match=rf"All the `{name}` values have to be greater than 0"):
        generator.generate((4,))
