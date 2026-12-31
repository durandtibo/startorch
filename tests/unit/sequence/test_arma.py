from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator

from startorch.core import Full
from startorch.sequence import Arma
from startorch.sequence.arma import _make_companion_matrix, _validate_coefficients
from startorch.tensor import Normal

############################################
#     Tests for _validate_coefficients     #
############################################


def test_validate_coefficients() -> None:
    assert _validate_coefficients([1, 0.5], "ar") == (1.0, 0.5)


def test_validate_coefficients_not_finite() -> None:
    with pytest.raises(ValueError, match=r"ar"):
        _validate_coefficients([math.nan], "ar")


def test_validate_coefficients_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"ma"):
        _validate_coefficients(["a"], "ma")


##########################
#     Tests for Arma     #
##########################


def test_arma_repr() -> None:
    assert str(Arma()).startswith("Arma(")


@pytest.mark.parametrize("size", [(2, 5), (0, 5), (2, 0), (2, 5, 3)])
def test_arma_generate_shape(size: tuple[int, ...]) -> None:
    assert Arma(ar=[0.5], ma=[0.5, 0.2]).generate(size).shape == size


def test_arma_generate_noise_only() -> None:
    values = Arma(warmup=0).generate((2, 4), rng=make_torch_generator(1))
    assert objects_are_equal(values, Normal().generate((2, 4), rng=make_torch_generator(1)))


def test_arma_generate_ar_order() -> None:
    values = Arma(ar=[0.0, 0.5], noise=1.0, warmup=0).generate((1, 5))
    assert objects_are_equal(values, torch.tensor([[1.0, 1.0, 1.5, 1.5, 1.75]]))


def test_arma_generate_ma_order() -> None:
    values = Arma(ma=[0.0, 2.0], noise=1.0, warmup=0).generate((1, 4))
    assert objects_are_equal(values, torch.tensor([[1.0, 1.0, 3.0, 3.0]]))


def test_arma_generate_ar_and_ma() -> None:
    values = Arma(ar=[0.5], ma=[1.0], noise=1.0, warmup=0).generate((1, 4))
    assert objects_are_equal(values, torch.tensor([[1.0, 2.5, 3.25, 3.625]]))


def test_arma_generate_ma_longer_than_sequence() -> None:
    values = Arma(ma=[1.0, 1.0, 1.0], noise=1.0, warmup=0).generate((1, 2))
    assert objects_are_equal(values, torch.tensor([[1.0, 2.0]]))


def test_arma_generate_warmup() -> None:
    values = Arma(ar=[0.5], noise=1.0, warmup=3).generate((1, 2))
    assert objects_are_equal(values, torch.tensor([[1.875, 1.9375]]))


def test_arma_generate_noise_generator() -> None:
    values = Arma(noise=Full(2.0), warmup=0).generate((1, 2))
    assert objects_are_equal(values, torch.full((1, 2), 2.0))


def test_arma_generate_one_dimension() -> None:
    with pytest.raises(ValueError, match=r"at least 2 dimension"):
        Arma().generate((3,))


def test_arma_incorrect_warmup() -> None:
    with pytest.raises(ValueError, match=r"warmup"):
        Arma(warmup=-1)


def test_arma_incorrect_noise() -> None:
    with pytest.raises(ValueError, match=r"noise"):
        Arma(noise=math.nan)


@pytest.mark.parametrize("name", ["ar", "ma"])
def test_arma_incorrect_coefficient(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        Arma(**{name: [math.inf]})


@pytest.mark.parametrize("ar", [[1.0], [3.0], [-1.0], [0.5, 0.5], [2.0, -1.0]])
def test_arma_non_stationary(ar: list[float]) -> None:
    with pytest.raises(ValueError, match=r"`ar` have to give a stationary process"):
        Arma(ar=ar)


############################################
#     Tests for _make_companion_matrix     #
############################################


def test_make_companion_matrix() -> None:
    assert objects_are_equal(
        _make_companion_matrix([1.0, 2.0, 3.0]),
        torch.tensor([[1.0, 2.0, 3.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64),
    )


def test_make_companion_matrix_one_coefficient() -> None:
    assert objects_are_equal(
        _make_companion_matrix([0.5]), torch.tensor([[0.5]], dtype=torch.float64)
    )
