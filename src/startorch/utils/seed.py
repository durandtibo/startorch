r"""Contain utility functions to manage random seeds."""

from __future__ import annotations

__all__ = [
    "get_generator_device",
]


from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def get_generator_device(rng: torch.Generator | None) -> torch.device | None:
    r"""Get the device where the values sampled by a random number
    generator have to be created.

    Args:
        rng: An optional random number generator.

    Returns:
        The device of ``rng``, or ``None`` (the default device of
            torch) if ``rng`` is ``None``.

    Example usage:

    ```pycon

    >>> from coola.random import make_torch_generator
    >>> from startorch.utils.seed import get_generator_device
    >>> get_generator_device(make_torch_generator(42))
    device(type='cpu')

    ```
    """
    return None if rng is None else rng.device
