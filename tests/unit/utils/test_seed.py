from __future__ import annotations

import torch

from startorch.utils.seed import get_generator_device, get_torch_generator

#########################################
#     Tests for get_torch_generator     #
#########################################


def test_get_torch_generator_same_seed() -> None:
    assert torch.randn(4, 6, generator=get_torch_generator(1)).equal(
        torch.randn(4, 6, generator=get_torch_generator(1))
    )


def test_get_torch_generator_different_seeds() -> None:
    assert not torch.randn(4, 6, generator=get_torch_generator(1)).equal(
        torch.randn(4, 6, generator=get_torch_generator(2))
    )


##########################################
#     Tests for get_generator_device     #
##########################################


def test_get_generator_device() -> None:
    assert get_generator_device(get_torch_generator(1)) == torch.device("cpu")


def test_get_generator_device_none() -> None:
    assert get_generator_device(None) is None
