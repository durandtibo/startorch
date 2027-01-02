from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import Triangular

################################
#     Tests for Triangular     #
################################


def test_triangular_bounds() -> None:
    values = Triangular(low=-1.0, high=2.0, mode=0.0).sample(1000, rng=1)
    assert torch.all((values >= -1.0) & (values <= 2.0))


def test_triangular_transform() -> None:
    value = Triangular().transform(
        torch.tensor([0.0, 0.25, 0.75]),
        torch.tensor(0.0),
        torch.tensor(2.0),
        torch.tensor(1.0),
    )
    assert value.tolist() == pytest.approx([0.0, math.sqrt(0.5), 2.0 - math.sqrt(0.5)])


@pytest.mark.parametrize(
    ("value", "mode", "expected"),
    [(0.5, 1.0, 0.5), (1.0, 1.0, 1.0), (1.5, 1.0, 0.5), (0.0, 0.0, 1.0), (2.0, 2.0, 1.0)],
)
def test_triangular_log_prob(value: float, mode: float, expected: float) -> None:
    density = Triangular().log_prob(
        torch.tensor(value), torch.tensor(0.0), torch.tensor(2.0), torch.tensor(mode)
    )
    assert density.exp().item() == pytest.approx(expected)


def test_triangular_log_prob_outside() -> None:
    density = Triangular().log_prob(
        torch.tensor(3.0), torch.tensor(0.0), torch.tensor(2.0), torch.tensor(1.0)
    )
    assert density.item() == -math.inf


def test_triangular_incorrect_bounds() -> None:
    with pytest.raises(ValueError, match=r"`low` has to be lower"):
        Triangular(low=1.0, high=1.0, mode=1.0)


def test_triangular_incorrect_mode() -> None:
    with pytest.raises(ValueError, match=r"`mode`"):
        Triangular(mode=2.0)
