from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.laws import Uniform
from startorch.processes import Arma, AutoRegressive

####################################
#     Tests for AutoRegressive     #
####################################


def test_autoregressive_values() -> None:
    expr = AutoRegressive([1.0, 1.0], noise=0.0, value=1.0, warmup=0)
    assert expr.sample(1, sizes={"time": 4}).tolist() == [[2.0, 3.0, 5.0, 8.0]]


def test_autoregressive_coefficient_order() -> None:
    # the first coefficient is the one of the previous step
    expr = AutoRegressive([2.0, 0.0], noise=0.0, value=1.0, warmup=0)
    assert expr.sample(1, sizes={"time": 3}).tolist() == [[2.0, 4.0, 8.0]]


def test_autoregressive_max_abs_value() -> None:
    expr = AutoRegressive([-2.0], noise=0.0, value=1.0, max_abs_value=3.0, warmup=0)
    assert expr.sample(1, sizes={"time": 3}).tolist() == [[-2.0, 3.0, -3.0]]


def test_autoregressive_warmup() -> None:
    expr = AutoRegressive([1.0], noise=1.0, warmup=2)
    assert expr.sample(1, sizes={"time": 2}).tolist() == [[3.0, 4.0]]


def test_autoregressive_expression_coefficient() -> None:
    expr = AutoRegressive(Uniform(-0.1, 0.1, shape=(3,)), order=3, shape=(2,))
    assert expr.sample(4, sizes={"time": 6}, rng=1).shape == (4, 6, 2)


def test_autoregressive_default_shape() -> None:
    assert AutoRegressive([0.5, 0.2]).sample(4, sizes={"time": 6}, rng=1).shape == (4, 6)


def test_autoregressive_default_same_seed() -> None:
    expr = AutoRegressive([0.5, 0.2])
    assert torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=1)
    )


def test_autoregressive_default_different_seeds() -> None:
    expr = AutoRegressive([0.5, 0.2])
    assert not torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=2)
    )


def test_autoregressive_default_config_round_trip() -> None:
    expr = AutoRegressive([0.5, 0.2])
    resolved = type(expr).resolve(expr.to_config())
    assert torch.equal(
        resolved.sample(3, sizes={"time": 5}, rng=1), expr.sample(3, sizes={"time": 5}, rng=1)
    )


def test_autoregressive_is_causal() -> None:
    expr = AutoRegressive([0.5, 0.2])
    assert objects_are_allclose(
        expr.sample(4, sizes={"time": 4}, rng=1), expr.sample(4, sizes={"time": 9}, rng=1)[:, :4]
    )


def test_autoregressive_missing_order() -> None:
    with pytest.raises(ValueError, match=r"`order` is required"):
        AutoRegressive(Uniform(shape=(2,)))


def test_autoregressive_scalar_coefficient() -> None:
    with pytest.raises(ValueError, match=r"`order` is required"):
        AutoRegressive(0.5)


def test_autoregressive_incorrect_order() -> None:
    with pytest.raises(ValueError, match=r"order"):
        AutoRegressive([0.5], order=0)


def test_autoregressive_incorrect_max_abs_value() -> None:
    with pytest.raises(ValueError, match=r"max_abs_value"):
        AutoRegressive([0.5], max_abs_value=0.0)


##########################
#     Tests for Arma     #
##########################


def test_arma_ar_values() -> None:
    assert Arma(ar=[0.5], noise=1.0, warmup=0).sample(1, sizes={"time": 3}).tolist() == [
        [1.0, 1.5, 1.75]
    ]


def test_arma_ma_values() -> None:
    assert Arma(ma=[0.5], noise=1.0, warmup=0).sample(1, sizes={"time": 3}).tolist() == [
        [1.0, 1.5, 1.5]
    ]


def test_arma_without_coefficients() -> None:
    assert Arma(noise=2.0, warmup=0).sample(1, sizes={"time": 3}).tolist() == [[2.0, 2.0, 2.0]]


def test_arma_shape_of_a_step() -> None:
    assert Arma(ar=[0.5], ma=[0.2], shape=(2,)).sample(4, sizes={"time": 6}, rng=1).shape == (
        4,
        6,
        2,
    )


def test_arma_shape() -> None:
    assert Arma(ar=[0.5], ma=[0.3]).sample(4, sizes={"time": 6}, rng=1).shape == (4, 6)


def test_arma_same_seed() -> None:
    expr = Arma(ar=[0.5], ma=[0.3])
    assert torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=1)
    )


def test_arma_different_seeds() -> None:
    expr = Arma(ar=[0.5], ma=[0.3])
    assert not torch.equal(
        expr.sample(4, sizes={"time": 6}, rng=1), expr.sample(4, sizes={"time": 6}, rng=2)
    )


def test_arma_config_round_trip() -> None:
    expr = Arma(ar=[0.5], ma=[0.3])
    resolved = type(expr).resolve(expr.to_config())
    assert torch.equal(
        resolved.sample(3, sizes={"time": 5}, rng=1), expr.sample(3, sizes={"time": 5}, rng=1)
    )


def test_arma_is_causal() -> None:
    expr = Arma(ar=[0.5], ma=[0.3])
    assert objects_are_allclose(
        expr.sample(4, sizes={"time": 4}, rng=1), expr.sample(4, sizes={"time": 9}, rng=1)[:, :4]
    )


def test_arma_not_stationary() -> None:
    with pytest.raises(ValueError, match=r"stationary"):
        Arma(ar=[1.5])


def test_arma_infinite_coefficient() -> None:
    with pytest.raises(ValueError, match=r"ma"):
        Arma(ma=[float("inf")])


@pytest.mark.parametrize("name", ["ar", "ma"])
def test_arma_coefficients_not_iterable(name: str) -> None:
    with pytest.raises(TypeError, match=rf"{name} must be an instance of .*Iterable"):
        Arma(**{name: 0.5})
