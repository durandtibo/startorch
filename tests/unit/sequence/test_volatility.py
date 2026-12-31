from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.core import Stream
from startorch.sequence import Garch

###########################
#     Tests for Garch     #
###########################


def test_garch_repr() -> None:
    assert repr(Garch()) == "Garch(omega=0.1, alpha=0.1, beta=0.8, warmup=100)"


@pytest.mark.parametrize("size", [(2, 5), (0, 5), (2, 0), (2, 5, 3)])
def test_garch_generate_shape(size: tuple[int, ...]) -> None:
    assert Garch().generate(size).shape == size


def test_garch_generate_empty_without_warmup() -> None:
    assert Garch(warmup=0).generate((2, 0)).shape == (2, 0)


def test_garch_generate_constant_variance() -> None:
    values = Garch(omega=4.0, alpha=0.0, beta=0.0, warmup=0).generate(
        (2, 5), rng=make_torch_generator(1)
    )
    assert objects_are_equal(
        values,
        2.0 * torch.randn(2, 5, generator=Stream.from_rng(make_torch_generator(1)).torch("cpu")),
    )


def test_garch_generate_recursion() -> None:
    values = Garch(omega=1.0, alpha=0.5, beta=0.0, warmup=0).generate(
        (1, 2), rng=make_torch_generator(1)
    )
    noise = torch.randn(1, 2, generator=Stream.from_rng(make_torch_generator(1)).torch("cpu"))
    first = noise[0, 0] * math.sqrt(2.0)
    assert values[0, 1].allclose((1.0 + 0.5 * first**2).sqrt() * noise[0, 1])


def test_garch_generate_long_term_variance() -> None:
    values = Garch(omega=0.2, alpha=0.1, beta=0.7).generate(
        (1000, 100), rng=make_torch_generator(1)
    )
    assert 0.95 < values.var().item() < 1.05


@pytest.mark.parametrize(
    ("name", "value"),
    [("omega", 0.0), ("alpha", -0.1), ("beta", -0.1), ("warmup", -1), ("omega", math.inf)],
)
def test_garch_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        Garch(**{name: value})


def test_garch_not_stationary() -> None:
    with pytest.raises(ValueError, match=r"lower than 1"):
        Garch(alpha=0.5, beta=0.5)
