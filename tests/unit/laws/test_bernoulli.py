from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.core.keys import Keys
from startorch.laws import Bernoulli


def keys(num_examples: int) -> Keys:
    return Keys((1, 2), torch.arange(num_examples))


###############################
#     Tests for Bernoulli     #
###############################


def test_bernoulli_sample() -> None:
    assert objects_are_equal(Bernoulli(prob=0.0).sample(3), torch.tensor([0, 0, 0]))


def test_bernoulli_infer() -> None:
    assert Bernoulli().infer({"prob": Var("float", (2,))}) == Var("int", (2,), categories=2)


def test_bernoulli_noise() -> None:
    noise = Bernoulli().noise((3,), keys=keys(3))
    assert objects_are_equal(noise, keys(3).uniform((3,)))


def test_bernoulli_transform() -> None:
    values = Bernoulli().transform(torch.tensor([0.1, 0.9]), torch.tensor(0.5))
    assert objects_are_equal(values, torch.tensor([1, 0]))


def test_bernoulli_log_prob() -> None:
    value = Bernoulli().log_prob(torch.tensor(1), torch.tensor(0.25))
    assert value.item() == pytest.approx(-1.3862944)


def test_bernoulli_incorrect_prob() -> None:
    with pytest.raises(ValueError, match=r"`prob`"):
        Bernoulli(prob=2.0)


def test_bernoulli_log_prob_outside_support() -> None:
    out = Bernoulli().log_prob(torch.tensor([-1, 2]), torch.tensor(0.3))
    assert objects_are_equal(out, torch.tensor([-torch.inf, -torch.inf]))
