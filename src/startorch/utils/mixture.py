r"""Contain the functions of the mixtures, where each row is created by
one of several children."""

from __future__ import annotations

__all__ = ["combine_rows", "sample_rows", "to_probabilities"]

from typing import TYPE_CHECKING

import torch
from coola.utils.tensor import to_tensor

from startorch.utils.seed import get_generator_device

if TYPE_CHECKING:
    from collections.abc import Sequence


def to_probabilities(weights: torch.Tensor | Sequence[float] | None, num: int) -> torch.Tensor:
    r"""Convert the weights of a mixture to probabilities.

    Args:
        weights: The weight of each child. ``None`` means that all the
            children have the same weight.
        num: The number of children.

    Returns:
        A new float tensor of shape ``(num,)`` whose sum is 1.

    Raises:
        ValueError: if the number of weights is not ``num``, if a
            weight is negative or not finite, or if all the weights are
            0.

    Example usage:

    ```pycon

    >>> from startorch.utils.mixture import to_probabilities
    >>> to_probabilities([1, 3], 2)
    tensor([0.2500, 0.7500])

    ```
    """
    if weights is None:
        weights = torch.ones(num)
    weights = to_tensor(weights).float()
    if weights.shape != (num,):
        msg = f"Expected {num} weights but received a tensor of shape {tuple(weights.shape)}"
        raise ValueError(msg)
    if not torch.isfinite(weights).all() or torch.any(weights < 0) or weights.sum() == 0:
        msg = f"The weights have to be finite, positive and not all equal to 0: {weights}"
        raise ValueError(msg)
    return weights / weights.sum()


def sample_rows(
    probabilities: torch.Tensor, num_rows: int, *, rng: torch.Generator | None = None
) -> list[torch.Tensor]:
    r"""Draw one child for each row of a mixture.

    Args:
        probabilities: The probability of each child, of shape
            ``(num_children,)``.
        num_rows: The number of rows. It can be 0.
        rng: An optional random number generator.

    Returns:
        For each child, the sorted indices of its rows. It is empty if
            the child was not drawn.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.mixture import sample_rows
    >>> sample_rows(torch.tensor([0.0, 1.0]), 3)
    [tensor([], dtype=torch.int64), tensor([0, 1, 2])]

    ```
    """
    device = get_generator_device(rng)
    # ``multinomial`` does not draw 0 samples.
    indices = (
        torch.multinomial(
            probabilities.to(device or "cpu"), num_rows, replacement=True, generator=rng
        )
        if num_rows
        else torch.empty(0, dtype=torch.long, device=device)
    )
    return [(indices == i).nonzero().flatten() for i in range(probabilities.numel())]


def combine_rows(rows: Sequence[torch.Tensor], pieces: Sequence[torch.Tensor]) -> torch.Tensor:
    r"""Put the rows created by the children of a mixture at their
    positions.

    Args:
        rows: For each child, the indices of its rows. Together they
            are all the rows of the output.
        pieces: For each child, its values: ``pieces[i][j]`` is the row
            ``rows[i][j]`` of the output. A child without a row also has
            a tensor, with 0 rows.

    Returns:
        The output tensor. Its data type is the promotion of the data
            types of all the pieces, and it is on the device of the
            first piece.

    Raises:
        ValueError: if the pieces do not have the same trailing shape.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.mixture import combine_rows
    >>> combine_rows(
    ...     [torch.tensor([1]), torch.tensor([0, 2])],
    ...     [torch.tensor([5]), torch.tensor([7.0, 8.0])],
    ... )
    tensor([7., 5., 8.])

    ```
    """
    shapes = [tuple(piece.shape[1:]) for piece in pieces]
    if len(set(shapes)) > 1:
        msg = f"The generators have different trailing shapes: {shapes}"
        raise ValueError(msg)
    dtype = pieces[0].dtype
    for piece in pieces[1:]:
        dtype = torch.promote_types(dtype, piece.dtype)
    device = pieces[0].device
    num_rows = sum(index.numel() for index in rows)
    output = torch.empty((num_rows, *shapes[0]), dtype=dtype, device=device)
    for index, piece in zip(rows, pieces, strict=True):
        output[index.to(device)] = piece.to(device=device, dtype=dtype)
    return output
