from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.laws.kernels import RBF, Kernel, Matern, Periodic

#########################
#     Tests for RBF     #
#########################


def test_rbf_repr() -> None:
    assert repr(RBF()) == "RBF(length_scale=1.0, variance=1.0)"


def test_rbf_values() -> None:
    values = RBF(length_scale=2.0, variance=3.0)(torch.tensor([0.0, 2.0]))
    assert objects_are_allclose(values, torch.tensor([3.0, 1.8195919]))


@pytest.mark.parametrize("name", ["length_scale", "variance"])
def test_rbf_incorrect_argument(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        RBF(**{name: 0.0})


def test_kernel_resolve() -> None:
    assert repr(Kernel.resolve(Matern(nu=0.5).to_config())) == repr(Matern(nu=0.5))


############################
#     Tests for Matern     #
############################


@pytest.mark.parametrize(
    ("nu", "value"),
    # exp(-1), (1 + sqrt(3)) exp(-sqrt(3)), (1 + sqrt(5) + 5 / 3) exp(-sqrt(5))
    [(0.5, 0.3678794), (1.5, 0.4833577), (2.5, 0.5239941)],
)
def test_matern_values(nu: float, value: float) -> None:
    assert objects_are_allclose(Matern(nu=nu)(torch.tensor([1.0])), torch.tensor([value]))


def test_matern_incorrect_nu() -> None:
    with pytest.raises(ValueError, match=r"`nu` has to be 0.5, 1.5 or 2.5"):
        Matern(nu=1.0)


##############################
#     Tests for Periodic     #
##############################


def test_periodic_values() -> None:
    values = Periodic(period=4.0)(torch.tensor([0.0, 2.0, 4.0]))
    assert objects_are_allclose(values, torch.tensor([1.0, 0.1353353, 1.0]), atol=1e-6)


def test_periodic_incorrect_period() -> None:
    with pytest.raises(ValueError, match=r"period"):
        Periodic(period=0.0)
