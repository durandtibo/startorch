from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import ChiSquare

###############################
#     Tests for ChiSquare     #
###############################


def test_chi_square_mean() -> None:
    values = ChiSquare(df=4.0).sample(20000, rng=1)
    assert values.double().mean().item() == pytest.approx(4.0, abs=0.1)


def test_chi_square_log_prob() -> None:
    value = ChiSquare(2.0).log_prob(torch.tensor(2.0), torch.tensor(2.0))
    # log(exp(-1) / 2)
    assert value.item() == pytest.approx(-1.6931471805599453)


def test_chi_square_log_prob_negative() -> None:
    assert ChiSquare(2.0).log_prob(torch.tensor(-1.0), torch.tensor(2.0)).item() == -math.inf


def test_chi_square_incorrect_df() -> None:
    with pytest.raises(ValueError, match=r"`df`"):
        ChiSquare(df=0.0)
