r"""Contain the functions of the padding masks of sequences of variable
lengths.

A mask has the shape ``(batch_size, seq_len)`` and is ``True`` on the
real steps, which come first. The other steps are padding.
"""

from __future__ import annotations

__all__ = ["find_real_steps", "make_mask"]

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

from startorch.utils.domain import NON_NEGATIVE_INTEGER


def make_mask(lengths: torch.Tensor, seq_len: int) -> torch.Tensor:
    r"""Make the padding mask of sequences from their lengths.

    Args:
        lengths: The number of real steps of each sequence, integers in
            ``[0, seq_len]``.
        seq_len: The length of the padded sequences.

    Returns:
        A boolean tensor of shape ``(*lengths.shape, seq_len)``, ``True``
            on the first ``lengths`` steps, on the device of
            ``lengths``.

    Raises:
        ValueError: if a length is not an integer in ``[0, seq_len]``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.mask import make_mask
    >>> make_mask(torch.tensor([1, 3]), 3)
    tensor([[ True, False, False],
            [ True,  True,  True]])

    ```
    """
    NON_NEGATIVE_INTEGER.check(lengths, "lengths")
    if torch.any(lengths > seq_len):
        msg = f"All the `lengths` values have to be lower or equal to {seq_len}"
        raise ValueError(msg)
    return torch.arange(seq_len, device=lengths.device) < lengths.unsqueeze(-1)


def find_real_steps(mask: torch.Tensor, value: torch.Tensor, key: str) -> torch.Tensor | None:
    r"""Find the real steps of a value in padded sequences.

    A value with less than 2 dimensions has no time axis, so it has no
    padding.

    Args:
        mask: The padding mask.
        value: The value.
        key: The key of the value, for the error message.

    Returns:
        A boolean tensor of shape ``(batch_size, seq_len, 1, ...)`` with
            the number of dimensions of the value, or ``None`` if the
            value has no time axis.

    Raises:
        TypeError: if the padding mask is not boolean.
        ValueError: if the padding mask does not have the shape
            ``(batch_size, seq_len)`` of the value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.mask import find_real_steps
    >>> find_real_steps(torch.tensor([[True, False]]), torch.zeros(1, 2, 1), "x")
    tensor([[[ True],
             [False]]])

    ```
    """
    if mask.dtype != torch.bool:
        msg = f"The padding mask has to be boolean (received {mask.dtype})"
        raise TypeError(msg)
    if mask.ndim == 2 and value.ndim < 2:
        return None
    if mask.ndim != 2 or value.shape[:2] != mask.shape:
        msg = (
            f"The padding mask has to have the shape (batch_size, seq_len) of the value of "
            f"{key!r} (received {tuple(mask.shape)} for a value of shape {tuple(value.shape)})"
        )
        raise ValueError(msg)
    return mask.to(value.device).view(*mask.shape, *[1] * (value.ndim - 2))


def apply_masks(
    value: torch.Tensor, axes: Sequence[str], masks: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    r"""Set the padded steps of a value to zero.

    Args:
        value: The value, of shape ``(num_examples, *axes, *event)``.
        axes: The names of the axes of the value.
        masks: The padding mask of each axis of variable size, of shape
            ``(num_examples, size)``.

    Returns:
        The value, a new tensor if a step can be padded.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.mask import apply_masks
    >>> apply_masks(torch.ones(1, 3), ("time",), {"time": torch.tensor([[True, True, False]])})
    tensor([[1., 1., 0.]])

    ```
    """
    for i, axis in enumerate(axes):
        if axis in masks:
            mask = masks[axis]
            shape = [len(mask), *[1] * (value.ndim - 1)]
            shape[1 + i] = mask.shape[1]
            value = value.masked_fill(~mask.reshape(shape), 0)
    return value
