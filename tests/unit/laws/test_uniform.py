from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Model
from startorch.core.keys import Keys
from startorch.laws import Uniform


def keys(num_examples: int) -> Keys:
    return Keys((1, 2), torch.arange(num_examples))


#############################
#     Tests for Uniform     #
#############################


def test_uniform_repr() -> None:
    assert repr(Uniform()) == "Uniform(low=0.0, high=1.0, shape=None, time=False)"


def test_uniform_sample_range() -> None:
    values = Uniform(2.0, 3.0).sample(1000, rng=1)
    assert torch.all((values >= 2.0) & (values < 3.0))


def test_uniform_sample_same_bounds() -> None:
    assert objects_are_equal(Uniform(2.0, 2.0).sample(3), torch.full((3,), 2.0))


def test_uniform_noise() -> None:
    noise = Uniform().noise((3,), keys=keys(3))
    assert objects_are_equal(noise, keys(3).uniform((3,)))


def test_uniform_transform() -> None:
    values = Uniform().transform(torch.tensor([0.0, 0.5]), torch.tensor(1.0), torch.tensor(3.0))
    assert objects_are_equal(values, torch.tensor([1.0, 2.0]))


def test_uniform_log_prob() -> None:
    values = Uniform().log_prob(torch.tensor([1.0, 4.0]), torch.tensor(0.0), torch.tensor(2.0))
    assert objects_are_equal(values, torch.tensor([-math.log(2.0), -math.inf]))


def test_uniform_incorrect_order() -> None:
    with pytest.raises(ValueError, match=r"`low` has to be lower or equal to `high`"):
        Uniform(2.0, 1.0)


def test_uniform_infinite_width() -> None:
    with pytest.raises(ValueError, match=r"`high - low` has to be finite"):
        Uniform(-3e38, 3e38)


def test_uniform_incorrect_generated_order() -> None:
    model = Model({"low": 2.0, "y": Uniform(low="low")})
    with pytest.raises(ValueError, match=r"`low` has to be lower or equal to `high`"):
        model.sample(2)
