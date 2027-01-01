from __future__ import annotations

import math

import pytest
import torch

from startorch.laws import AsinhUniform

##################################
#     Tests for AsinhUniform     #
##################################


def test_asinh_uniform_sample_range() -> None:
    values = AsinhUniform(-5.0, 5.0).sample(1000, rng=1)
    assert torch.all((values >= -5.0) & (values <= 5.0))


def test_asinh_uniform_log_prob() -> None:
    value = AsinhUniform(0.0, 1.0).log_prob(
        torch.tensor(0.0), torch.tensor(-1.0), torch.tensor(1.0)
    )
    assert value.item() == pytest.approx(-0.5668735)


def test_asinh_uniform_log_prob_outside() -> None:
    value = AsinhUniform(0.0, 1.0).log_prob(
        torch.tensor(3.0), torch.tensor(-1.0), torch.tensor(1.0)
    )
    assert value.item() == pytest.approx(-math.inf)


def test_asinh_uniform_incorrect_order() -> None:
    with pytest.raises(ValueError, match=r"lower or equal"):
        AsinhUniform(2.0, 1.0)
