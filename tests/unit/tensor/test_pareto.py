from __future__ import annotations

import pytest
import torch
from coola.random import make_torch_generator

from startorch.tensor import Pareto, Uniform

############################
#     Tests for Pareto     #
############################


def test_pareto_repr() -> None:
    assert repr(Pareto(2.0)) == (
        "Pareto(concentration=2.0, scale=1.0, min_value=None, max_value=None)"
    )


def test_pareto_generate_values_above_scale() -> None:
    values = Pareto(2.0, 3.0).generate((1000,), rng=make_torch_generator(1))
    assert torch.all(values >= 3.0)


def test_pareto_generate_max_value_equal_to_scale() -> None:
    assert torch.equal(Pareto(2.0, 3.0, max_value=3.0).generate((4,)), torch.full((4,), 3.0))


def test_pareto_incorrect_constant_max_value() -> None:
    with pytest.raises(ValueError, match=r"`scale` that is higher than"):
        Pareto(scale=3.0, max_value=2.0)


def test_pareto_incorrect_sampled_scale() -> None:
    generator = Pareto(scale=Uniform(3.0, 4.0), max_value=2.0)
    with pytest.raises(ValueError, match=r"`scale` that is higher than"):
        generator.generate((4,))
