from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Model
from startorch.laws import (
    Bernoulli,
    Categorical,
    Dirichlet,
    Integer,
    Normal,
    Permutation,
    Poisson,
    Truncated,
    ZeroInflated,
)

##################################
#     Tests for ZeroInflated     #
##################################


def test_zero_inflated_repr() -> None:
    assert "(zero_prob): 0.3" in repr(ZeroInflated(Poisson(), 0.3))


@pytest.mark.parametrize(
    "law", [Categorical([1.0, 1.0]), Dirichlet([1.0, 1.0]), Permutation(2), 1.0]
)
def test_zero_inflated_incorrect_law(law: object) -> None:
    with pytest.raises(TypeError, match=r"`law` has to be a law without other dimension"):
        ZeroInflated(law)


def test_zero_inflated_nested() -> None:
    with pytest.raises(TypeError, match=r"`law` has to be a law without other dimension"):
        ZeroInflated(ZeroInflated(Poisson()))


@pytest.mark.parametrize("zero_prob", [-0.1, 1.1])
def test_zero_inflated_incorrect_zero_prob(zero_prob: float) -> None:
    with pytest.raises(ValueError, match=r"`zero_prob`"):
        ZeroInflated(Poisson(), zero_prob)


def test_zero_inflated_incorrect_inner_relation() -> None:
    model = Model({"x": 2.0, "y": ZeroInflated(Truncated(Normal(), low="x", high=1.0))})
    with pytest.raises(ValueError, match=r"`low` has to be lower or equal to `high`"):
        model.sample(2)


@pytest.mark.parametrize(
    ("law", "kind", "categories"),
    [(Poisson(), "int", None), (Bernoulli(), "int", 2), (Normal(), "float", None)],
)
def test_zero_inflated_schema(law: object, kind: str, categories: int | None) -> None:
    var = Model({"x": ZeroInflated(law)}).schema["x"]
    assert (var.kind, var.categories) == (kind, categories)


def test_zero_inflated_integer_inner_law() -> None:
    values = ZeroInflated(Integer(2, 3), 0.0).sample(3, rng=1)
    assert objects_are_equal(values, torch.tensor([2, 2, 2]))


def test_zero_inflated_all_zeros() -> None:
    values = ZeroInflated(Normal(), 1.0).sample(3, rng=1)
    assert objects_are_equal(values, torch.zeros(3))


def test_zero_inflated_fraction_of_zeros() -> None:
    values = ZeroInflated(Normal(), 0.3).sample(20000, rng=1)
    assert (values == 0).float().mean().item() == pytest.approx(0.3, abs=0.02)


def test_zero_inflated_shape() -> None:
    assert ZeroInflated(Poisson(shape=(3,))).sample(2, rng=1).shape == (2, 3)


def test_zero_inflated_time() -> None:
    assert ZeroInflated(Poisson(axes="time")).sample(2, sizes={"time": 4}, rng=1).shape == (2, 4)


def test_zero_inflated_keeps_noise() -> None:
    low = ZeroInflated(Normal(), 0.2).sample(100, rng=1)
    high = ZeroInflated(Normal(mean=1.0), 0.2).sample(100, rng=1)
    assert torch.allclose(high[low != 0], low[low != 0] + 1.0)


def test_zero_inflated_log_prob_integer_zero() -> None:
    value = ZeroInflated(Poisson()).log_prob(torch.tensor(0), torch.tensor(1.0), torch.tensor(0.5))
    # log(0.5 + 0.5 * exp(-1))
    assert value.item() == pytest.approx(-0.3798855)


def test_zero_inflated_log_prob_integer_non_zero() -> None:
    value = ZeroInflated(Poisson()).log_prob(torch.tensor(1), torch.tensor(1.0), torch.tensor(0.5))
    # log(0.5) - 1
    assert value.item() == pytest.approx(-1.6931472)


def test_zero_inflated_log_prob_float_zero() -> None:
    value = ZeroInflated(Normal()).log_prob(
        torch.tensor(0.0), torch.tensor(0.0), torch.tensor(1.0), torch.tensor(0.25)
    )
    assert value.item() == pytest.approx(math.log(0.25))


def test_zero_inflated_log_prob_float_without_zeros() -> None:
    value = ZeroInflated(Normal()).log_prob(
        torch.tensor(0.0), torch.tensor(0.0), torch.tensor(1.0), torch.tensor(0.0)
    )
    assert value.item() == pytest.approx(-0.9189385)


def test_zero_inflated_configuration() -> None:
    law = ZeroInflated(Poisson(2.0), 0.3)
    resolved = ZeroInflated.resolve(law.to_config())
    assert objects_are_equal(resolved.sample(5, rng=1), law.sample(5, rng=1))
