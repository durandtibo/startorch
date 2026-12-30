r"""Contain the tensor generator that implements a mixture."""

from __future__ import annotations

from coola.utils.tensor import to_tensor
from coola.validation import validate_not_empty

__all__ = ["Choice"]

from typing import TYPE_CHECKING

import torch

from startorch.tensor.base import TensorGenerator
from startorch.utils.seed import get_generator_device
from startorch.utils.weight import prepare_weights

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.utils.typing import Size


class Choice(TensorGenerator):
    r"""Implement a tensor generator that selects one tensor generator
    for each example (dimension 0).

    The indices are drawn first, then each selected generator creates
    the examples it was chosen for, in the order of ``generators``. A
    generator that is not selected is not called.

    Args:
        generators: The tensor generators or their configurations.
        weights: The weight of each generator. ``None`` means that all
            the generators have the same weight.

    Raises:
        ValueError: if ``generators`` is empty or the weights are not
            valid.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Choice, Full
    >>> generator = Choice([Full(0.0), Full(1.0)], weights=[1.0, 3.0])
    >>> generator.generate((4, 3))
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        generators: Sequence[TensorGenerator | dict | float],
        weights: Sequence[float] | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        validate_not_empty(generators, name="generators")
        self._generators = tuple(TensorGenerator.resolve(generator) for generator in generators)
        self._weights = None if weights is None else to_tensor(weights).clone()
        self._probabilities = prepare_weights(self._weights, len(self._generators))

    def generate(self, size: Size, *, rng: torch.Generator | None = None) -> torch.Tensor:
        if not size:
            msg = "size has to have at least one dimension (received an empty size)"
            raise ValueError(msg)
        device = get_generator_device(rng)
        if size[0] == 0:
            return torch.empty(size, device=device)
        indices = torch.multinomial(
            self._probabilities.to(device or "cpu"), size[0], replacement=True, generator=rng
        )
        pieces = []
        for i, generator in enumerate(self._generators):
            rows = (indices == i).nonzero().flatten()
            if rows.numel():
                pieces.append((rows, generator.generate((rows.numel(), *size[1:]), rng=rng)))
        dtype = pieces[0][1].dtype
        for _, piece in pieces[1:]:
            dtype = torch.promote_types(dtype, piece.dtype)
        output = torch.empty(size, dtype=dtype, device=pieces[0][1].device)
        for rows, piece in pieces:
            output[rows] = piece.to(dtype)
        return output
