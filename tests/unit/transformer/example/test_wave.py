from __future__ import annotations

import torch

from startorch.transformer.example import Wave

##########################
#     Tests for Wave     #
##########################


def test_wave_transform() -> None:
    data = {
        "t": torch.tensor([0.0, 1.0]),
        "f": torch.tensor([0.25, 0.25]),
        "p": torch.zeros(2),
        "a": torch.tensor([2.0, 2.0]),
    }
    out = Wave(value="t", frequency="f", phase="p", amplitude="a", output="y").transform(data)
    assert torch.allclose(out["y"], torch.tensor([0.0, 2.0]))
