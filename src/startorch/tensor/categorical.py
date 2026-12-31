r"""Contain the implementation of tensor generators where the values are
sampled from a categorical distribution."""

from __future__ import annotations

__all__ = ["Multinomial"]

import math
from typing import TYPE_CHECKING

import torch

from startorch.core.field import Field
from startorch.core.generator import Generator
from startorch.utils.mixture import to_probabilities
from startorch.utils.tensor import to_data_tensor
from startorch.utils.validation import validate_ndim

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class Multinomial(Generator):
    r"""Implement a class to generate tensors of categorical variables
    where each value is sampled from a multinomial distribution.

    Args:
        weights: The vector of weights associated at each
            category. It must be a float tensor of shape
            ``(num_categories,)``. The weights have to be non-negative
            with a positive sum, but do not need to sum to 1. A
            category of weight 0 is never sampled.

    Raises:
        ValueError: if the weights are not a 1D tensor of finite
            non-negative values with a positive sum.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.tensor import Multinomial
    >>> generator = Multinomial(torch.ones(10))
    >>> generator
    Multinomial(weights=tensor([1., 1., 1., 1., 1., 1., 1., 1., 1., 1.]))
    >>> generator.generate(size=(4, 12))
    tensor([[...]])

    ```
    """

    spec = Field("int", ())

    def __init__(self, weights: torch.Tensor | Sequence[float]) -> None:
        super().__init__()
        self._weights = to_data_tensor(weights).clone()
        validate_ndim(self._weights, 1, "weights")
        self._probabilities = to_probabilities(self._weights)

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        if math.prod(size) == 0:
            return torch.empty(size, dtype=torch.long, device=device)
        probabilities = self._probabilities.to(device)
        return torch.multinomial(
            probabilities, math.prod(size), replacement=True, generator=stream.torch(device)
        ).view(*size)
