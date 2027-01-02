from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core.keys import Keys
from startorch.laws.samplers import (
    _block_size,
    _invert,
    _reject,
    binomial,
    log_standard_gamma,
    poisson,
)

NUM = 20_000


def keys(num_examples: int = NUM) -> Keys:
    return Keys((5, 7), torch.arange(num_examples))


########################################
#     Tests for log_standard_gamma     #
########################################


@pytest.mark.parametrize("concentration", [0.3, 1.0, 4.5])
def test_log_standard_gamma_mean(concentration: float) -> None:
    values = log_standard_gamma(torch.full((NUM,), concentration), keys()).exp()
    assert values.mean().item() == pytest.approx(concentration, abs=0.06)


def test_log_standard_gamma_small_concentration_is_finite() -> None:
    assert log_standard_gamma(torch.full((NUM,), 1e-3), keys()).isfinite().all()


def test_log_standard_gamma_examples_do_not_depend_on_the_others() -> None:
    values = log_standard_gamma(torch.full((4, 2), 0.5), keys(4))
    alone = log_standard_gamma(torch.full((1, 2), 0.5), Keys((5, 7), torch.tensor([3])))
    assert objects_are_equal(alone, values[3:])


#############################
#     Tests for poisson     #
#############################


@pytest.mark.parametrize("rate", [0.5, 5.0, 10.0, 200.0])
def test_poisson_mean(rate: float) -> None:
    values = poisson(torch.full((NUM,), rate), keys())
    assert values.double().mean().item() == pytest.approx(rate, rel=0.04)


@pytest.mark.parametrize("rate", [5.0, 200.0])
def test_poisson_variance(rate: float) -> None:
    values = poisson(torch.full((NUM,), rate), keys())
    assert values.double().var().item() == pytest.approx(rate, rel=0.05)


def test_poisson_zero_rate() -> None:
    assert objects_are_equal(poisson(torch.zeros(3), keys(3)), torch.zeros(3, dtype=torch.long))


def test_poisson_mixed_rates_do_not_depend_on_the_others() -> None:
    values = poisson(torch.tensor([3.0, 300.0]), keys(2))
    alone = poisson(torch.tensor([300.0]), Keys((5, 7), torch.tensor([1])))
    assert objects_are_equal(alone, values[1:])


##############################
#     Tests for binomial     #
##############################


@pytest.mark.parametrize(("num_trials", "prob"), [(20, 0.2), (20, 0.8), (500, 0.4), (500, 0.9)])
def test_binomial_mean(num_trials: int, prob: float) -> None:
    values = binomial(torch.full((NUM,), num_trials), torch.full((NUM,), prob), keys())
    assert values.double().mean().item() == pytest.approx(num_trials * prob, rel=0.02)


@pytest.mark.parametrize("prob", [0.0, 1.0])
def test_binomial_certain(prob: float) -> None:
    values = binomial(torch.full((3,), 50.0), torch.full((3,), prob), keys(3))
    assert values.tolist() == [int(50 * prob)] * 3


def test_binomial_no_trial() -> None:
    assert binomial(torch.zeros(3), torch.full((3,), 0.5), keys(3)).tolist() == [0, 0, 0]


#############################
#     Tests for _invert     #
#############################


def test_invert() -> None:
    # the probabilities 0.25, 0.5 and 0.25 of 0, 1 and 2
    ratios = {1: 2.0, 2: 0.5, 3: 0.0}
    values = _invert(
        torch.tensor([0.0, 0.25, 0.74, 0.75], dtype=torch.float64),
        torch.full((4,), 0.25, dtype=torch.float64),
        lambda k, i: torch.full((len(i),), ratios[k], dtype=torch.float64),
    )
    assert values.tolist() == [0.0, 1.0, 1.0, 2.0]


def test_invert_stops_at_the_end_of_the_support() -> None:
    values = _invert(torch.tensor([0.9]), torch.tensor([0.5]), lambda _k, i: torch.zeros(len(i)))
    assert values.tolist() == [1.0]


#############################
#     Tests for _reject     #
#############################


def attempt(_site: object, pending: torch.Tensor, number: int) -> tuple:
    # the element ``i`` is accepted at the attempt ``i``
    return torch.full((len(pending),), float(number)), pending <= number


def test_reject() -> None:
    values = torch.zeros(3)
    assert _reject(keys(3).site((3,)), values, attempt).tolist() == [0.0, 1.0, 2.0]


def test_reject_pending() -> None:
    values = torch.full((3,), -1.0)
    out = _reject(keys(3).site((3,)), values, attempt, pending=torch.tensor([False, False, True]))
    assert out.tolist() == [-1.0, -1.0, 2.0]


def test_reject_does_not_change_the_values() -> None:
    values = torch.full((3,), -1.0)
    _reject(keys(3).site((3,)), values, attempt)
    assert values.tolist() == [-1.0, -1.0, -1.0]


@pytest.mark.parametrize("block", [2, 3, 8])
def test_invert_block(block: int) -> None:
    uniform = torch.linspace(0.0, 0.999, 50, dtype=torch.float64)
    first = torch.full((50,), -6.0, dtype=torch.float64).exp()
    mean = torch.full((50,), 6.0, dtype=torch.float64)
    expected = _invert(uniform, first, lambda k, i: mean[i] / k)
    assert objects_are_equal(
        _invert(uniform, first, lambda k, i: mean[i] / k, block=block), expected
    )


def test_invert_block_end_of_the_support() -> None:
    # the probabilities 0.25, 0.5 and 0.25 of 0, 1 and 2, whose total rounds below the uniform value
    ratios = torch.tensor([0.0, 2.0, 0.5, 0.0, 0.0, 0.0])
    values = _invert(
        torch.tensor([1.5]),
        torch.tensor([0.25]),
        lambda k, i: ratios[k.long().clamp(max=5)].expand(len(i), len(k)),
        block=4,
    )
    assert values.tolist() == [3.0]


#################################
#     Tests for _block_size     #
#################################


@pytest.mark.parametrize(("means", "expected"), [([0.5, 4.0], 1), ([0.5, 4.5], 8)])
def test_block_size(means: list[float], expected: int) -> None:
    assert _block_size(torch.tensor(means)) == expected
