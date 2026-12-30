from __future__ import annotations

import torch

from startorch.sequence import Arange
from startorch.tensor import SineWave

##############################
#     Tests for SineWave     #
##############################


def test_sine_wave_generate() -> None:
    generator = SineWave(value=Arange(), frequency=0.25, phase=0.0, amplitude=2.0)
    values = generator.generate((1, 4))
    assert torch.allclose(values, torch.tensor([[0.0, 2.0, 0.0, -2.0]]), atol=1e-6)
