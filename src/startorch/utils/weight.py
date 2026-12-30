r"""Contain utility functions to prepare weighted generators."""

from __future__ import annotations

from startorch.utils.validation import validate_all_finite

__all__ = ["prepare_probabilities"]


from typing import TYPE_CHECKING

from startorch.utils.conversion import to_tensor

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch


def prepare_probabilities(weights: torch.Tensor | Sequence[float]) -> torch.Tensor:
    r"""Convert un-normalized positive weights to probabilities.

    Args:
        weights: The vector of weights associated to each
            category. The weights have to be positive. It must be a
            float tensor of shape ``(num_categories,)`` or a
            ``Sequence``.

    Returns:
        The vector of probability associated at each category.
            The output is a ``torch.Tensor`` of type float and
            shape ``(num_categories,)``

    Raises:
        ValueError: if the weights are not valid.

    Example usage:

    ```pycon

    >>> from startorch.utils.weight import prepare_probabilities
    >>> prepare_probabilities([1, 1, 1, 1])
    tensor([0.2500, 0.2500, 0.2500, 0.2500])

    ```
    """
    weights = to_tensor(weights)
    if weights.ndim != 1:
        msg = f"weights has to be a 1D tensor (received a {weights.ndim}D tensor)"
        raise ValueError(msg)
    validate_all_finite(weights, "weights")
    if weights.min() < 0:
        msg = (
            f"The values in weights have to be positive (min: {weights.min()}  weights: {weights})"
        )
        raise ValueError(msg)
    if weights.sum() == 0:
        msg = (
            f"The sum of the weights has to be greater than 0 (sum: {weights.sum()}  "
            f"weights: {weights})"
        )
        raise ValueError(msg)
    return weights.float() / weights.sum()
