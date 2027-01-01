from __future__ import annotations

import torch

from startorch.core import Particles

###############################
#     Tests for Particles     #
###############################


def test_particles() -> None:
    particles = Particles({}, torch.ones(1), 1.0)
    assert (particles.values, particles.effective_sample_size) == ({}, 1.0)
