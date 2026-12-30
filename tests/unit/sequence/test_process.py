from __future__ import annotations

import math

import pytest
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.sequence import PoissonProcess

####################################
#     Tests for PoissonProcess     #
####################################


def test_poisson_process_repr() -> None:
    assert repr(PoissonProcess(rate=2)) == "PoissonProcess(rate=2.0)"


@pytest.mark.parametrize("size", [(2, 5), (0, 5), (2, 0), (2, 5, 3)])
def test_poisson_process_generate_shape(size: tuple[int, ...]) -> None:
    assert PoissonProcess().generate(size).shape == size


def test_poisson_process_generate_increasing() -> None:
    times = PoissonProcess().generate((4, 100), rng=make_torch_generator(1))
    assert times.diff(dim=1).min().item() >= 0


def test_poisson_process_generate_rate() -> None:
    times = PoissonProcess(rate=4.0).generate((100, 100), rng=make_torch_generator(1))
    assert 24.0 < times[:, -1].mean().item() < 26.0


def test_poisson_process_generate_same_rng() -> None:
    assert objects_are_equal(
        PoissonProcess().generate((2, 3), rng=make_torch_generator(1)),
        PoissonProcess().generate((2, 3), rng=make_torch_generator(1)),
    )


@pytest.mark.parametrize("rate", [0.0, math.inf])
def test_poisson_process_incorrect_rate(rate: float) -> None:
    with pytest.raises(ValueError, match=r"rate"):
        PoissonProcess(rate=rate)
