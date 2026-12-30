from __future__ import annotations

import torch
from coola.random import make_torch_generator

from startorch.utils.seed import get_generator_device

##########################################
#     Tests for get_generator_device     #
##########################################


def test_get_generator_device() -> None:
    assert get_generator_device(make_torch_generator(1)) == torch.device("cpu")


def test_get_generator_device_none() -> None:
    assert get_generator_device(None) is None
