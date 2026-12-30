from __future__ import annotations

import math

import pytest
import torch
from coola.random import make_torch_generator

from startorch.sequence import Wiener

############################
#     Tests for Wiener     #
############################


def test_wiener_generate_starts_at_zero() -> None:
    assert torch.equal(Wiener().generate((3, 5, 2))[:, 0], torch.zeros(3, 2))


def test_wiener_generate_zero_std() -> None:
    assert torch.equal(Wiener(std=0.0).generate((2, 4)), torch.zeros(2, 4))


def test_wiener_incorrect_std() -> None:
    with pytest.raises(ValueError, match=r"std must be greater than or equal to 0"):
        Wiener(std=-1.0)


@pytest.mark.parametrize("std", [math.nan, math.inf])
def test_wiener_not_finite_std(std: float) -> None:
    with pytest.raises(ValueError, match=r"std must be finite"):
        Wiener(std)


def test_wiener_std_scales_the_increments() -> None:
    assert torch.allclose(
        Wiener(std=2.0).generate((2, 4), rng=make_torch_generator(1)),
        Wiener().generate((2, 4), rng=make_torch_generator(1)) * 2.0,
    )
