from __future__ import annotations

import math

import pytest
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.sequence import HawkesProcess, PoissonProcess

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


###################################
#     Tests for HawkesProcess     #
###################################


def test_hawkes_process_repr() -> None:
    assert repr(HawkesProcess()) == "HawkesProcess(baseline=1.0, branching=0.5, decay=1.0)"


@pytest.mark.parametrize("size", [(2, 5), (0, 5), (2, 0), (2, 5, 3)])
def test_hawkes_process_generate_shape(size: tuple[int, ...]) -> None:
    assert HawkesProcess().generate(size).shape == size


def test_hawkes_process_generate_increasing() -> None:
    times = HawkesProcess().generate((4, 100), rng=make_torch_generator(1))
    assert times.diff(dim=1).min().item() >= 0


def test_hawkes_process_generate_without_excitation() -> None:
    times = HawkesProcess(baseline=4.0, branching=0.0).generate(
        (100, 100), rng=make_torch_generator(1)
    )
    assert 24.0 < times[:, -1].mean().item() < 26.0


def test_hawkes_process_generate_mean_rate() -> None:
    # the long-term rate is baseline / (1 - branching) = 2
    times = HawkesProcess(baseline=1.0, branching=0.5, decay=5.0).generate(
        (100, 400), rng=make_torch_generator(1)
    )
    assert 1.9 < (200 / (times[:, -1] - times[:, 199])).mean().item() < 2.15


@pytest.mark.parametrize(
    ("name", "value"),
    [("baseline", 0.0), ("branching", 1.0), ("branching", -0.1), ("decay", math.inf)],
)
def test_hawkes_process_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        HawkesProcess(**{name: value})
