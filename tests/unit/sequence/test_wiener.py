from __future__ import annotations

import pytest
import torch

from startorch.sequence import Wiener

############################
#     Tests for Wiener     #
############################


def test_wiener_generate_starts_at_zero() -> None:
    assert torch.equal(Wiener().generate((3, 5, 2))[:, 0], torch.zeros(3, 2))


def test_wiener_generate_zero_step_size() -> None:
    assert torch.equal(Wiener(step_size=0.0).generate((2, 4)), torch.zeros(2, 4))


def test_wiener_incorrect_step_size() -> None:
    with pytest.raises(ValueError, match=r"step_size has to be greater or equal to 0"):
        Wiener(step_size=-1.0)
