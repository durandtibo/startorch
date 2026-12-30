r"""Contain utility functions for PyTorch tensors."""

from __future__ import annotations

__all__ = ["linear", "shuffle_batch", "sine_wave"]

import math

import torch

from startorch.utils.seed import get_generator_device


def linear(value: torch.Tensor, slope: torch.Tensor, intercept: torch.Tensor) -> torch.Tensor:
    r"""Compute ``slope * value + intercept``.

    Args:
        value: The input values.
        slope: The slopes.
        intercept: The intercepts.

    Returns:
        The result, a new tensor.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.tensor import linear
    >>> linear(torch.tensor(2.0), torch.tensor(3.0), torch.tensor(1.0))
    tensor(7.)

    ```
    """
    return value * slope + intercept


def sine_wave(
    value: torch.Tensor,
    frequency: torch.Tensor,
    phase: torch.Tensor,
    amplitude: torch.Tensor,
) -> torch.Tensor:
    r"""Compute ``amplitude * sin(2 * pi * frequency * value + phase)``.

    Args:
        value: The input values.
        frequency: The frequencies.
        phase: The phases.
        amplitude: The amplitudes.

    Returns:
        The result, a new tensor.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.tensor import sine_wave
    >>> sine_wave(torch.tensor(0.0), torch.tensor(1.0), torch.tensor(0.0), torch.tensor(1.0))
    tensor(0.)

    ```
    """
    return torch.sin(2.0 * math.pi * frequency * value + phase) * amplitude


def shuffle_batch(
    batch: dict[str, torch.Tensor], *, rng: torch.Generator | None = None
) -> dict[str, torch.Tensor]:
    r"""Shuffle the examples of a batch with the same permutation for all
    the values.

    Unlike ``batchtensor.nested.shuffle_along_batch``, the permutation
    is created on the device of ``rng``, so any generator can be used.

    Args:
        batch: The values, whose dimension 0 is the batch dimension. It
            cannot be empty.
        rng: An optional random number generator.

    Returns:
        A new dictionary with the shuffled values.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.tensor import shuffle_batch
    >>> shuffle_batch({"a": torch.arange(4)})
    {'a': tensor([...])}

    ```
    """
    num_examples = next(iter(batch.values())).shape[0]
    permutation = torch.randperm(num_examples, generator=rng, device=get_generator_device(rng))
    return {key: value[permutation.to(value.device)] for key, value in batch.items()}
