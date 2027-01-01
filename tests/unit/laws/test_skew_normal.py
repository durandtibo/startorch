from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.laws import SkewNormal

################################
#     Tests for SkewNormal     #
################################


def test_skew_normal_mean() -> None:
    # the mean is delta * sqrt(2 / pi), with delta = 3 / sqrt(10)
    values = SkewNormal(skewness=3.0).sample(50000, rng=1)
    assert values.double().mean().item() == pytest.approx(0.756939756605, abs=0.02)


def test_skew_normal_without_skewness_is_normal() -> None:
    value = torch.tensor([-1.0, 0.0, 2.0])
    actual = SkewNormal().log_prob(value, torch.tensor(0.0), torch.tensor(1.0), torch.tensor(0.0))
    assert objects_are_allclose(actual, torch.distributions.Normal(0.0, 1.0).log_prob(value))


def test_skew_normal_density_integrates_to_1() -> None:
    value = torch.linspace(-10.0, 10.0, 4001, dtype=torch.float64)
    one = torch.tensor(1.0, dtype=torch.float64)
    density = SkewNormal().log_prob(value, one, 2 * one, -4 * one).exp()
    assert torch.trapezoid(density, value).item() == pytest.approx(1.0, abs=1e-4)


def test_skew_normal_incorrect_scale() -> None:
    with pytest.raises(ValueError, match=r"`scale`"):
        SkewNormal(scale=0.0)
