from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Model
from startorch.laws import HalfNormal, LogNormal, Normal

############################
#     Tests for Normal     #
############################


def test_normal_repr() -> None:
    assert repr(Normal()) == "Normal(mean=0.0, std=1.0, shape=None, time=False)"


def test_normal_sample_moments() -> None:
    values = Normal(mean=2.0, std=0.5).sample(10000, rng=1)
    assert torch.allclose(
        torch.stack([values.mean(), values.std()]), torch.tensor([2.0, 0.5]), atol=0.05
    )


def test_normal_noise() -> None:
    noise = Normal().noise(
        (3,), generator=torch.Generator().manual_seed(1), device=torch.device("cpu")
    )
    assert objects_are_equal(noise, torch.randn(3, generator=torch.Generator().manual_seed(1)))


def test_normal_transform() -> None:
    values = Normal().transform(torch.tensor([0.0, 1.0]), torch.tensor(1.0), torch.tensor(2.0))
    assert objects_are_equal(values, torch.tensor([1.0, 3.0]))


def test_normal_log_prob() -> None:
    value = Normal().log_prob(torch.tensor(0.0), torch.tensor(0.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-0.9189385)


@pytest.mark.parametrize("std", [0.0, -1.0])
def test_normal_incorrect_std(std: float) -> None:
    with pytest.raises(ValueError, match=r"`std` values have to be greater than 0"):
        Normal(std=std)


def test_normal_incorrect_generated_std() -> None:
    model = Model({"s": -1.0, "y": Normal(std="s")})
    with pytest.raises(ValueError, match=r"`std`"):
        model.sample(2)


################################
#     Tests for HalfNormal     #
################################


def test_half_normal_mean() -> None:
    values = HalfNormal(std=2.0).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(1.5957691, abs=0.05)


def test_half_normal_log_prob() -> None:
    value = HalfNormal().log_prob(torch.tensor(0.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-0.2257913)


def test_half_normal_log_prob_negative() -> None:
    value = HalfNormal().log_prob(torch.tensor(-1.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-math.inf)


def test_half_normal_incorrect_std() -> None:
    with pytest.raises(ValueError, match=r"`std`"):
        HalfNormal(std=0.0)


def test_half_normal_truncation() -> None:
    truncation = HalfNormal().truncation(torch.tensor(2.0))
    assert truncation.forward(torch.tensor(4.0)).item() == pytest.approx(2.0)


def test_half_normal_truncation_inverse() -> None:
    truncation = HalfNormal().truncation(torch.tensor(2.0))
    assert truncation.inverse(torch.tensor(2.0)).item() == pytest.approx(4.0)


###############################
#     Tests for LogNormal     #
###############################


def test_log_normal_mean() -> None:
    values = LogNormal(std=0.5).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(1.1331485, abs=0.05)


def test_log_normal_log_prob() -> None:
    value = LogNormal().log_prob(torch.tensor(1.0), torch.tensor(0.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-0.9189385)


def test_log_normal_log_prob_negative() -> None:
    value = LogNormal().log_prob(torch.tensor(-1.0), torch.tensor(0.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-math.inf)


def test_log_normal_incorrect_std() -> None:
    with pytest.raises(ValueError, match=r"`std`"):
        LogNormal(std=-1.0)


def test_log_normal_truncation() -> None:
    truncation = LogNormal().truncation(torch.tensor(0.0), torch.tensor(2.0))
    assert truncation.forward(torch.tensor(7.389056)).item() == pytest.approx(1.0)


def test_log_normal_truncation_inverse() -> None:
    truncation = LogNormal().truncation(torch.tensor(0.0), torch.tensor(2.0))
    assert truncation.inverse(torch.tensor(1.0)).item() == pytest.approx(7.389056)


################################
#     Tests for Truncation     #
################################


def test_normal_truncation() -> None:
    truncation = Normal().truncation(torch.tensor(1.0), torch.tensor(2.0))
    assert truncation.forward(torch.tensor(5.0)).item() == pytest.approx(2.0)


def test_normal_truncation_inverse() -> None:
    truncation = Normal().truncation(torch.tensor(1.0), torch.tensor(2.0))
    assert truncation.inverse(torch.tensor(2.0)).item() == pytest.approx(5.0)
