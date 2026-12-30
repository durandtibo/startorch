from __future__ import annotations

import pytest
import torch
from coola.random import make_torch_generator

from startorch.tensor import Bernoulli, Binomial, NegativeBinomial, Uniform

###############################
#     Tests for Bernoulli     #
###############################


def test_bernoulli_repr() -> None:
    assert repr(Bernoulli(prob=0.2)) == "Bernoulli(prob=0.2)"


@pytest.mark.parametrize(("prob", "value"), [(0.0, 0.0), (1.0, 1.0)])
def test_bernoulli_generate_certain(prob: float, value: float) -> None:
    assert torch.equal(Bernoulli(prob).generate((4, 3)), torch.full((4, 3), value))


def test_bernoulli_generate_values() -> None:
    values = Bernoulli().generate((1000,), rng=make_torch_generator(1))
    assert values.unique().tolist() == [0.0, 1.0]


def test_bernoulli_generate_prob_generator() -> None:
    values = Bernoulli(Uniform(1.0, 1.0)).generate((4,), rng=make_torch_generator(1))
    assert torch.equal(values, torch.ones(4))


@pytest.mark.parametrize("prob", [-0.1, 1.1])
def test_bernoulli_incorrect_prob(prob: float) -> None:
    with pytest.raises(ValueError, match=r"All the `prob` values have to be in \[0, 1\]"):
        Bernoulli(prob)


def test_bernoulli_incorrect_sampled_prob() -> None:
    generator = Bernoulli(Uniform(2.0, 3.0))
    with pytest.raises(ValueError, match=r"All the `prob` values have to be in \[0, 1\]"):
        generator.generate((4,))


##############################
#     Tests for Binomial     #
##############################


def test_binomial_repr() -> None:
    assert repr(Binomial(10, 0.2)) == "Binomial(num_trials=10, prob=0.2)"


@pytest.mark.parametrize(("prob", "value"), [(0.0, 0.0), (1.0, 7.0)])
def test_binomial_generate_certain(prob: float, value: float) -> None:
    assert torch.equal(Binomial(7, prob).generate((4, 3)), torch.full((4, 3), value))


def test_binomial_generate_zero_trial() -> None:
    assert torch.equal(Binomial(0, 0.5).generate((4,)), torch.zeros(4))


def test_binomial_generate_values() -> None:
    values = Binomial(3, 0.5).generate((1000,), rng=make_torch_generator(1))
    assert values.unique().tolist() == [0.0, 1.0, 2.0, 3.0]


def test_binomial_generate_parameter_generators() -> None:
    values = Binomial(Uniform(4.0, 4.0), Uniform(1.0, 1.0)).generate((3,))
    assert torch.equal(values, torch.full((3,), 4.0))


@pytest.mark.parametrize("num_trials", [-1, 1.5])
def test_binomial_incorrect_num_trials(num_trials: float) -> None:
    with pytest.raises(ValueError, match=r"All the `num_trials` values have to be"):
        Binomial(num_trials)


@pytest.mark.parametrize("prob", [-0.1, 1.1])
def test_binomial_incorrect_prob(prob: float) -> None:
    with pytest.raises(ValueError, match=r"All the `prob` values have to be in \[0, 1\]"):
        Binomial(prob=prob)


def test_binomial_incorrect_sampled_num_trials() -> None:
    generator = Binomial(Uniform(0.2, 0.8))
    with pytest.raises(ValueError, match=r"All the `num_trials` values have to be integers"):
        generator.generate((4,))


######################################
#     Tests for NegativeBinomial     #
######################################


def test_negative_binomial_repr() -> None:
    generator = NegativeBinomial(3.0, 0.2)
    assert repr(generator) == "NegativeBinomial(num_successes=3.0, prob=0.2)"


def test_negative_binomial_generate_certain_success() -> None:
    assert torch.equal(NegativeBinomial(5.0, 1.0).generate((4, 3)), torch.zeros(4, 3))


def test_negative_binomial_generate_values_are_counts() -> None:
    values = NegativeBinomial(2.5, 0.3).generate((1000,), rng=make_torch_generator(1))
    assert torch.all((values >= 0) & (values == values.round()))


def test_negative_binomial_generate_parameter_generators() -> None:
    generator = NegativeBinomial(Uniform(1.0, 2.0), Uniform(1.0, 1.0))
    assert torch.equal(generator.generate((3,)), torch.zeros(3))


def test_negative_binomial_incorrect_num_successes() -> None:
    with pytest.raises(ValueError, match=r"All the `num_successes` values have to be greater"):
        NegativeBinomial(0.0)


@pytest.mark.parametrize(("prob", "match"), [(0.0, "greater than 0"), (1.1, r"in \[0, 1\]")])
def test_negative_binomial_incorrect_prob(prob: float, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        NegativeBinomial(prob=prob)
