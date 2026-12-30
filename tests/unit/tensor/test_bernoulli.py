from __future__ import annotations

import pytest
import torch
from coola.random import make_torch_generator

from startorch.tensor import Bernoulli, Uniform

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
