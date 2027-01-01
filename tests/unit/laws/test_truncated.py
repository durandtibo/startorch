from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Model
from startorch.core.keys import Keys
from startorch.laws import Exponential, Normal, Truncated, Uniform


def keys(num_examples: int) -> Keys:
    return Keys((1, 2), torch.arange(num_examples))


###############################
#     Tests for Truncated     #
###############################


def test_truncated_sample_range() -> None:
    values = Truncated(Normal(), low=9.0, high=10.0).sample(1000, rng=1)
    assert torch.all((values >= 9.0) & (values <= 10.0))


def test_truncated_sample_unbounded_is_finite() -> None:
    values = Truncated(Normal()).sample(1000, rng=1)
    assert torch.all(torch.isfinite(values))


def test_truncated_sample_degenerate_interval() -> None:
    assert objects_are_equal(Truncated(Normal(), low=1.0, high=1.0).sample(2), torch.ones(2))


def test_truncated_sample_shape() -> None:
    assert Truncated(Normal(shape=(3,)), low=0.0).sample(2).shape == (2, 3)


def test_truncated_keeps_the_noise_when_the_bounds_change() -> None:
    first = Truncated(Normal(), low=-1.0, high=1.0).sample(10, rng=1)
    second = Truncated(Normal(), low=-2.0, high=2.0).sample(10, rng=1)
    assert objects_are_equal(first.argsort(), second.argsort())


def test_truncated_generated_bounds() -> None:
    model = Model({"low": 2.0, "x": Truncated(Exponential(), low="low", high=3.0)})
    assert torch.all(model.sample(100, rng=1)["x"] >= 2.0)


def test_truncated_no_probability_mass() -> None:
    with pytest.raises(ValueError, match=r"no representable probability mass"):
        Truncated(Normal(), low=1e30).sample(2)


def test_truncated_noise_dtype() -> None:
    noise = Truncated(Normal()).noise((2,), keys=keys(2))
    assert noise.dtype == torch.float64


def test_truncated_transform() -> None:
    value = Truncated(Normal()).transform(
        torch.tensor(0.5, dtype=torch.float64),
        torch.tensor(3.0),
        torch.tensor(1.0),
        torch.tensor(-math.inf),
        torch.tensor(math.inf),
    )
    assert value.item() == pytest.approx(3.0)


def test_truncated_parameter_domains() -> None:
    assert list(Truncated(Normal()).parameter_domains) == ["mean", "std", "low", "high"]


def test_truncated_log_prob_integrates_to_one() -> None:
    values = torch.linspace(-1.0, 2.0, 3001)
    density = Truncated(Normal(), low=-1.0, high=2.0).log_prob(
        values, torch.tensor(0.0), torch.tensor(1.0), torch.tensor(-1.0), torch.tensor(2.0)
    )
    assert torch.trapezoid(density.exp(), values).item() == pytest.approx(1.0, abs=1e-4)


def test_truncated_log_prob_upper_tail() -> None:
    value = Truncated(Exponential(), low=2.0).log_prob(
        torch.tensor(2.0), torch.tensor(1.0), torch.tensor(2.0), torch.tensor(math.inf)
    )
    assert value.item() == pytest.approx(0.0, abs=1e-5)


def test_truncated_log_prob_outside() -> None:
    value = Truncated(Normal(), low=0.0).log_prob(
        torch.tensor(-1.0),
        torch.tensor(0.0),
        torch.tensor(1.0),
        torch.tensor(0.0),
        torch.tensor(1.0),
    )
    assert value.item() == -math.inf


@pytest.mark.parametrize("law", [Uniform(), 1.0, "x"])
def test_truncated_incorrect_law(law: object) -> None:
    with pytest.raises(TypeError, match=r"can be truncated"):
        Truncated(law)


def test_truncated_incorrect_order() -> None:
    with pytest.raises(ValueError, match=r"`low` has to be lower or equal to `high`"):
        Truncated(Normal(), low=1.0, high=0.0)


def test_truncated_nan_bound() -> None:
    with pytest.raises(ValueError, match=r"`low` has to be lower or equal to `high`"):
        Truncated(Normal(), low=math.nan)


def test_truncated_outside_support() -> None:
    with pytest.raises(ValueError, match=r"greater than the lower end"):
        Truncated(Exponential(), high=0.0)


def test_truncated_configuration() -> None:
    law = Truncated(Normal(mean=1.0), low=0.0)
    assert repr(Truncated.resolve(law.to_config())) == repr(law)
