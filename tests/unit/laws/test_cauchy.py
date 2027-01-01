from __future__ import annotations

import pytest
import torch

from startorch.laws import Cauchy

############################
#     Tests for Cauchy     #
############################


def test_cauchy_sample_median() -> None:
    assert Cauchy(loc=3.0).sample(20000, rng=1).median().item() == pytest.approx(3.0, abs=0.05)


def test_cauchy_log_prob() -> None:
    value = Cauchy().log_prob(torch.tensor(0.0), torch.tensor(0.0), torch.tensor(1.0))
    assert value.item() == pytest.approx(-1.1447299)


def test_cauchy_incorrect_scale() -> None:
    with pytest.raises(ValueError, match=r"`scale`"):
        Cauchy(scale=0.0)


def test_cauchy_truncation() -> None:
    truncation = Cauchy().truncation(torch.tensor(1.0), torch.tensor(2.0))
    assert truncation.forward(torch.tensor(5.0)).item() == pytest.approx(2.0)


def test_cauchy_truncation_inverse() -> None:
    truncation = Cauchy().truncation(torch.tensor(1.0), torch.tensor(2.0))
    assert truncation.inverse(torch.tensor(2.0)).item() == pytest.approx(5.0)
