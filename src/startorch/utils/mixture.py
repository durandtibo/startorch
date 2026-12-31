r"""Contain the functions of the mixtures, where each row is created by
one of several children."""

from __future__ import annotations

__all__ = ["combine_rows", "rescale_weights", "sample_rows", "to_probabilities"]

from typing import TYPE_CHECKING

import torch

from startorch.utils.device import get_device
from startorch.utils.tensor import to_data_tensor

if TYPE_CHECKING:
    from collections.abc import Sequence


def rescale_weights(weights: torch.Tensor) -> torch.Tensor:
    r"""Rescale weights whose sum overflows their data type.

    Args:
        weights: The weights, finite, non-negative and with a positive
            sum along the last dimension.

    Returns:
        ``weights`` itself if all the sums are finite. Otherwise the
            weights divided by the largest one of the last dimension,
            which keeps their proportions.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.mixture import rescale_weights
    >>> rescale_weights(torch.tensor([3e38, 3e38]))
    tensor([1., 1.])

    ```
    """
    if torch.isfinite(weights.sum(dim=-1)).all():
        return weights
    return weights / weights.amax(dim=-1, keepdim=True)


def to_probabilities(
    weights: torch.Tensor | Sequence[float] | None,
    num: int | None = None,
    *,
    name: str = "weights",
) -> torch.Tensor:
    r"""Convert weights to probabilities along the last dimension.

    Args:
        weights: The weights. ``None`` means that all the ``num``
            items have the same weight.
        num: The expected number of weights, or ``None`` for any
            shape with at least one dimension.
        name: The variable name.

    Returns:
        A new ``float32`` tensor of the shape of ``weights`` whose sum
            along the last dimension is 1.

    Raises:
        ValueError: if ``weights`` and ``num`` are both ``None``, if
            the shape is not ``(num,)``, or if the weights
            are a scalar, are not finite and non-negative, or do not
            have a positive sum along the last dimension.

    Example usage:

    ```pycon

    >>> from startorch.utils.mixture import to_probabilities
    >>> to_probabilities([1, 3], 2)
    tensor([0.2500, 0.7500])

    ```
    """
    if weights is None:
        if num is None:
            msg = f"`num` is required if `{name}` is None"
            raise ValueError(msg)
        weights = torch.ones(num, device="cpu")
    weights = to_data_tensor(weights).float()
    if num is not None and weights.shape != (num,):
        msg = f"Expected {num} {name} but received a tensor of shape {tuple(weights.shape)}"
        raise ValueError(msg)
    if (
        weights.ndim == 0
        or not torch.isfinite(weights).all()
        or torch.any(weights < 0)
        or torch.any(weights.sum(dim=-1) == 0)
    ):
        msg = f"The {name} have to be finite, non-negative and have a positive sum: {weights}"
        raise ValueError(msg)
    weights = rescale_weights(weights)
    return weights / weights.sum(dim=-1, keepdim=True)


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
    device = get_device(rng)
    # ``multinomial`` does not draw 0 samples.
    indices = (
        torch.multinomial(probabilities.to(device), num_rows, replacement=True, generator=rng)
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
