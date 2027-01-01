from __future__ import annotations

import pytest
import torch

from startorch.laws import Laplace

#############################
#     Tests for Laplace     #
#############################


def test_laplace_mean() -> None:
    values = Laplace(loc=2.0).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(2.0, abs=0.05)


def test_laplace_log_prob() -> None:
    value = Laplace().log_prob(torch.tensor(0.0), torch.tensor(0.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-0.6931472)


def test_laplace_incorrect_scale() -> None:
    with pytest.raises(ValueError, match=r"`scale`"):
        Laplace(scale=0.0)


def test_laplace_truncation() -> None:
    truncation = Laplace().truncation(torch.tensor(1.0), torch.tensor(2.0))
    assert truncation.forward(torch.tensor(5.0)).item() == pytest.approx(2.0)


def test_laplace_truncation_inverse() -> None:
    truncation = Laplace().truncation(torch.tensor(1.0), torch.tensor(2.0))
    assert truncation.inverse(torch.tensor(2.0)).item() == pytest.approx(5.0)
