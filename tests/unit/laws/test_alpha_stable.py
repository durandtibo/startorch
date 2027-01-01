from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.laws import AlphaStable

#################################
#     Tests for AlphaStable     #
#################################


def draw(*args: float, **kwargs: float) -> torch.Tensor:
    return AlphaStable(*args, **kwargs).sample(100000, rng=1).double()


def test_alpha_stable_2_is_normal() -> None:
    assert draw(2.0).var().item() == pytest.approx(2.0, abs=0.05)


def test_alpha_stable_1_is_cauchy() -> None:
    # the quartiles of the standard Cauchy law are -1 and 1
    assert draw(1.0).abs().median().item() == pytest.approx(1.0, abs=0.02)


def characteristic(values: torch.Tensor) -> torch.Tensor:
    return torch.stack([values.cos().mean(), values.sin().mean()])


@pytest.mark.parametrize(
    ("alpha", "skewness", "expected"),
    [
        # exp(-1) * (cos(b), sin(b)), with b = skewness * tan(pi * alpha / 2)
        (0.5, 0.5, [0.32284458, 0.17637077]),
        (1.5, 0.5, [0.32284458, -0.17637077]),
        (1.0, 0.5, [0.36787944, 0.0]),
    ],
)
def test_alpha_stable_characteristic_function(
    alpha: float, skewness: float, expected: list
) -> None:
    assert objects_are_allclose(
        characteristic(draw(alpha, skewness)),
        torch.tensor(expected, dtype=torch.float64),
        atol=0.01,
    )


def test_alpha_stable_location_and_scale() -> None:
    standard = AlphaStable(1.5).sample(5, rng=1)
    assert objects_are_allclose(
        AlphaStable(1.5, loc=1.0, scale=2.0).sample(5, rng=1), 1.0 + 2.0 * standard
    )


def test_alpha_stable_values_are_finite() -> None:
    assert torch.isfinite(draw(1.2, -1.0)).all()


def test_alpha_stable_no_density() -> None:
    with pytest.raises(NotImplementedError, match=r"has no density"):
        AlphaStable(1.5).log_prob(torch.tensor(0.0))


@pytest.mark.parametrize(
    ("name", "value"), [("alpha", 0.0), ("alpha", 2.5), ("skewness", 1.5), ("scale", 0.0)]
)
def test_alpha_stable_incorrect_parameter(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=f"`{name}`"):
        AlphaStable(**{"alpha": 1.5, name: value})
