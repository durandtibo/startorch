from __future__ import annotations

import pytest
import torch
from coola.random import make_torch_generator

from startorch.tensor import Gamma, Uniform

###########################
#     Tests for Gamma     #
###########################


def test_gamma_repr() -> None:
    assert repr(Gamma(2.0, 0.5)) == "Gamma(concentration=2.0, rate=0.5)"


@pytest.mark.parametrize("size", [(4,), (2, 3, 1), (0, 3)])
def test_gamma_generate_shape(size: tuple[int, ...]) -> None:
    assert Gamma().generate(size).shape == size


def test_gamma_generate_positive() -> None:
    values = Gamma(0.5, 2.0).generate((1000,), rng=make_torch_generator(1))
    assert torch.all(values >= 0)


def test_gamma_generate_rate_scales_values() -> None:
    assert torch.allclose(
        Gamma(2.0, 4.0).generate((10,), rng=make_torch_generator(1)),
        Gamma(2.0, 1.0).generate((10,), rng=make_torch_generator(1)) / 4.0,
    )


def test_gamma_generate_parameter_generators() -> None:
    generator = Gamma(Uniform(1.0, 2.0), Uniform(1.0, 2.0))
    assert generator.generate((10,), rng=make_torch_generator(1)).shape == (10,)


@pytest.mark.parametrize("name", ["concentration", "rate"])
def test_gamma_incorrect_parameter(name: str) -> None:
    with pytest.raises(ValueError, match=rf"All the `{name}` values have to be greater than 0"):
        Gamma(**{name: 0.0})


@pytest.mark.parametrize("name", ["concentration", "rate"])
def test_gamma_incorrect_sampled_parameter(name: str) -> None:
    generator = Gamma(**{name: Uniform(-2.0, -1.0)})
    with pytest.raises(ValueError, match=rf"All the `{name}` values have to be greater than 0"):
        generator.generate((4,))
