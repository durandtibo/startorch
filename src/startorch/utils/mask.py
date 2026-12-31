r"""Contain the functions of the padding masks of sequences of variable
lengths.

A mask has the shape ``(batch_size, seq_len)`` and is ``True`` on the
real steps, which come first. The other steps are padding.
"""

from __future__ import annotations

__all__ = ["make_mask"]

import torch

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
