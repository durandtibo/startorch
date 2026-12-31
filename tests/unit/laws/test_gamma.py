from __future__ import annotations

import math

import pytest
import torch

from startorch.core import Var
from startorch.laws import Beta, Dirichlet, Gamma, InverseGamma, StudentT

###########################
#     Tests for Gamma     #
###########################


def test_gamma_mean() -> None:
    values = Gamma(concentration=4.0, rate=2.0).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(2.0, abs=0.05)


def test_gamma_log_prob() -> None:
    value = Gamma().log_prob(torch.tensor(1.0), torch.tensor(1.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-1.0)


def test_gamma_log_prob_negative() -> None:
    value = Gamma().log_prob(torch.tensor(-1.0), torch.tensor(2.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-math.inf)


def test_gamma_incorrect_rate() -> None:
    with pytest.raises(ValueError, match=r"`rate`"):
        Gamma(rate=0.0)


##########################
#     Tests for Beta     #
##########################


def test_beta_mean() -> None:
    values = Beta(alpha=1.0, beta=3.0).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(0.25, abs=0.02)


def test_beta_log_prob() -> None:
    value = Beta().log_prob(torch.tensor(0.5), torch.tensor(2.0), torch.tensor(2.0))
    assert value.item() == pytest.approx(0.4054651)


def test_beta_log_prob_outside() -> None:
    value = Beta().log_prob(torch.tensor(2.0), torch.tensor(2.0), torch.tensor(2.0))
    assert value.item() == pytest.approx(-math.inf)


def test_beta_incorrect_alpha() -> None:
    with pytest.raises(ValueError, match=r"`alpha`"):
        Beta(alpha=0.0)


###############################
#     Tests for Dirichlet     #
###############################


def test_dirichlet_sample_sum() -> None:
    values = Dirichlet([1.0, 2.0, 3.0]).sample(10, rng=1)
    assert torch.allclose(values.sum(dim=1), torch.ones(10))


def test_dirichlet_sample_shape() -> None:
    assert Dirichlet([1.0, 1.0], shape=(4,)).sample(3).shape == (3, 4, 2)


def test_dirichlet_core_shape() -> None:
    assert Dirichlet([1.0]).core_shape({"concentration": Var("float", (4, 3))}) == (3,)


def test_dirichlet_log_prob() -> None:
    value = Dirichlet([1.0]).log_prob(torch.tensor([0.5, 0.5]), torch.tensor([1.0, 1.0]))
    assert value.item() == pytest.approx(0.0)


def test_dirichlet_incorrect_concentration() -> None:
    with pytest.raises(ValueError, match=r"`concentration`"):
        Dirichlet([0.0, 1.0])


##############################
#     Tests for StudentT     #
##############################


def test_student_t_mean() -> None:
    values = StudentT(df=10.0, loc=1.0).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(1.0, abs=0.05)


def test_student_t_log_prob() -> None:
    value = StudentT(df=1.0).log_prob(
        torch.tensor(0.0), torch.tensor(1.0), torch.tensor(0.0), torch.tensor(1.0)
    )
    assert value.item() == pytest.approx(-1.1447299)


def test_student_t_incorrect_df() -> None:
    with pytest.raises(ValueError, match=r"`df`"):
        StudentT(df=0.0)


##################################
#     Tests for InverseGamma     #
##################################


def test_inverse_gamma_repr() -> None:
    assert repr(InverseGamma()) == (
        "InverseGamma(concentration=1.0, rate=1.0, shape=None, time=False)"
    )


def test_inverse_gamma_mean() -> None:
    values = InverseGamma(concentration=5.0, rate=2.0).sample(20000, rng=1)
    # rate / (concentration - 1)
    assert values.mean().item() == pytest.approx(0.5, abs=0.02)


def test_inverse_gamma_log_prob() -> None:
    value = InverseGamma().log_prob(torch.tensor(2.0), torch.tensor(3.0), torch.tensor(1.0))
    # -log(2) - 4 log(2) - 1 / 2
    assert value.item() == pytest.approx(-3.9657359)


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_inverse_gamma_log_prob_outside(value: float) -> None:
    output = InverseGamma().log_prob(torch.tensor(value), torch.tensor(3.0), torch.tensor(1.0))
    assert output.item() == pytest.approx(-math.inf)


@pytest.mark.parametrize("name", ["concentration", "rate"])
def test_inverse_gamma_incorrect_parameter(name: str) -> None:
    with pytest.raises(ValueError, match=rf"`{name}`"):
        InverseGamma(**{name: 0.0})
