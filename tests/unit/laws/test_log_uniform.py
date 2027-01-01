from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import LogUniform

################################
#     Tests for LogUniform     #
################################


def test_log_uniform_sample_range() -> None:
    values = LogUniform(1.0, 100.0).sample(1000, rng=1)
    assert torch.all((values >= 1.0) & (values <= 100.0))


def test_log_uniform_log_prob() -> None:
    value = LogUniform(1.0, 2.0).log_prob(torch.tensor(2.0), torch.tensor(1.0), torch.tensor(4.0))
    assert value.item() == pytest.approx(-1.0197808)


def test_log_uniform_log_prob_outside() -> None:
    value = LogUniform(1.0, 2.0).log_prob(torch.tensor(8.0), torch.tensor(1.0), torch.tensor(4.0))
    assert value.item() == pytest.approx(-math.inf)


def test_log_uniform_incorrect_low() -> None:
    with pytest.raises(ValueError, match=r"`low` values have to be greater than 0"):
        LogUniform(0.0, 1.0)


def test_log_uniform_incorrect_order() -> None:
    with pytest.raises(ValueError, match=r"lower or equal"):
        LogUniform(2.0, 1.0)
