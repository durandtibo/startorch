from __future__ import annotations

import pytest
import torch

from startorch.laws import GeneralizedExtremeValue

#############################################
#     Tests for GeneralizedExtremeValue     #
#############################################


def gev(value: float, concentration: float) -> float:
    return (
        GeneralizedExtremeValue()
        .log_prob(
            torch.tensor(value),
            torch.tensor(0.0),
            torch.tensor(1.0),
            torch.tensor(concentration),
        )
        .item()
    )


@pytest.mark.parametrize(
    ("value", "concentration", "expected"),
    [
        (0.0, 0.0, -1.0),
        (0.0, 0.5, -1.0),
        # -(1 + 0.5) * 2 * log(2) - 1 / 4
        (2.0, 0.5, -2.3294415416798357),
        (3.0, -0.5, -torch.inf),
        (-3.0, 0.5, -torch.inf),
    ],
)
def test_generalized_extreme_value_log_prob(
    value: float, concentration: float, expected: float
) -> None:
    assert gev(value, concentration) == pytest.approx(expected)


@pytest.mark.parametrize("concentration", [-0.3, 0.0, 0.3])
def test_generalized_extreme_value_distribution_function(concentration: float) -> None:
    values = GeneralizedExtremeValue(concentration=concentration).sample(50000, rng=1)
    # the probability of a value lower than 0 is exp(-1)
    assert (values <= 0).double().mean().item() == pytest.approx(0.36787944117, abs=0.01)


def test_generalized_extreme_value_bounded_upper_tail() -> None:
    values = GeneralizedExtremeValue(concentration=-0.5).sample(10000, rng=1)
    assert values.max().item() <= 2.0


def test_generalized_extreme_value_incorrect_scale() -> None:
    with pytest.raises(ValueError, match=r"`scale`"):
        GeneralizedExtremeValue(scale=0.0)
