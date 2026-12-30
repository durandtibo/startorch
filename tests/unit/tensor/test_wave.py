from __future__ import annotations

import math

import pytest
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


@pytest.mark.parametrize("name", ["frequency", "phase", "amplitude"])
@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_sine_wave_not_finite_parameter(name: str, value: float) -> None:
    kwargs = {"value": 1.0, "frequency": 1.0, "phase": 0.0, "amplitude": 1.0}
    kwargs[name] = value
    with pytest.raises(ValueError, match=rf"`{name}` values have to be finite"):
        SineWave(**kwargs)
