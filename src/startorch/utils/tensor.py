r"""Contain utility functions for PyTorch tensors."""

from __future__ import annotations

__all__ = ["circulant", "linear", "shapes_are_equal", "shuffle_batch", "sine_wave"]

import math
from typing import TYPE_CHECKING

import torch

from startorch.utils.seed import get_generator_device

if TYPE_CHECKING:
    from collections.abc import Sequence


def shapes_are_equal(tensors: Sequence[torch.Tensor]) -> bool:
    r"""Return ``True`` if the shapes of several tensors are equal,
    otherwise ``False``.

    This method does not check the values or the data type of the
    tensors.

    Args:
        tensors: The tensors to check.

    Returns:
        ``True`` if all the tensors have the same shape, otherwise
            ``False``. By design, this function returns ``False`` if
            no tensor is provided.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.tensor import shapes_are_equal
    >>> shapes_are_equal([torch.rand(2, 3), torch.rand(2, 3)])
    True
    >>> shapes_are_equal([torch.rand(2, 3), torch.rand(2, 3, 1)])
    False

    ```
    """
    if not tensors:
        return False
    shape = tensors[0].shape
    return all(shape == tensor.shape for tensor in tensors[1:])


def circulant(vector: torch.Tensor) -> torch.Tensor:
    r"""Return a circulant matrix of shape ``(n, n)``.

    Args:
        vector: The base vector of shape ``(n,)`` used to generate
            the circulant matrix.

    Returns:
        A circulant matrix of shape ``(n, n)``.

    Raises:
        ValueError: if the input tensor is not a vector.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.tensor import circulant
    >>> c = circulant(torch.arange(5))
    >>> c
    tensor([[0, 1, 2, 3, 4],
            [4, 0, 1, 2, 3],
            [3, 4, 0, 1, 2],
            [2, 3, 4, 0, 1],
            [1, 2, 3, 4, 0]])
    >>> c = circulant(torch.tensor([1, 2, 3, 0]))
    >>> c
    tensor([[1, 2, 3, 0],
            [0, 1, 2, 3],
            [3, 0, 1, 2],
            [2, 3, 0, 1]])

    ```
    """
    if vector.ndim != 1:
        msg = f"Expected a vector but received a {vector.ndim}-d tensor"
        raise ValueError(msg)
    n = vector.shape[0]
    if n == 0:
        return vector.new_empty((0, 0))
    return (
        torch.cat(
            [vector.flip((0,)), torch.narrow(vector.flip((0,)), dim=0, start=0, length=n - 1)],
            dim=0,
        )
        .unfold(0, n, 1)
        .flip((1,))
    )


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
