r"""Contain the utility function that gives the device where values are
created."""

from __future__ import annotations

__all__ = ["get_device"]


import torch


def get_device(rng: torch.Generator | None) -> torch.device:
    r"""Get the device where the values sampled by a random number
    generator have to be created.

    Args:
        rng: An optional random number generator.

    Returns:
        The device of ``rng``, or the default device of torch if
            ``rng`` is ``None``.

    Example usage:

    ```pycon

    >>> from coola.random import make_torch_generator
    >>> from startorch.utils.device import get_device
    >>> get_device(make_torch_generator(42))
    device(type='cpu')

    ```
    """
    return torch.get_default_device() if rng is None else rng.device
