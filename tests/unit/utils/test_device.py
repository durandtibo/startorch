from __future__ import annotations

from unittest.mock import patch

import torch
from coola.random import make_torch_generator

from startorch.utils.device import get_device

################################
#     Tests for get_device     #
################################


def test_get_device() -> None:
    assert get_device(make_torch_generator(1)) == torch.device("cpu")


def test_get_device_none() -> None:
    assert get_device(None) == torch.get_default_device()


def test_get_device_none_default_device() -> None:
    with patch("torch.get_default_device", return_value=torch.device("meta")):
        assert get_device(None) == torch.device("meta")
