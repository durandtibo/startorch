r"""Contain the example generator that mixes several generators."""

from __future__ import annotations

from coola.utils.tensor import to_tensor
from coola.validation import validate_not_empty

__all__ = ["Choice"]

from typing import TYPE_CHECKING

import torch

from startorch.example.base import ExampleGenerator
from startorch.utils.seed import get_generator_device
from startorch.utils.weight import prepare_weights

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.utils.typing import Size


class Choice(ExampleGenerator):
    r"""Implement an example generator that draws one generator per
    example (dimension 0).

    Each generator creates only the rows it was chosen for.

    Args:
        generators: The example generators or their configurations. They
            have to create the same keys.
        weights: The weight of each generator. ``None`` means the same
            weight for all of them.

    Raises:
        ValueError: if there is no generator, the weights are not valid
            or the size is empty.
        KeyError: at generation, if the generators create different
            keys.

    Example usage:

    ```pycon

    >>> from startorch.example import Choice, Fields
    >>> generator = Choice([Fields({"a": 0.0}), Fields({"a": 1.0})])
    >>> generator.generate((4,))
    {'a': tensor([...])}

    ```
    """

    def __init__(
        self,
        generators: Sequence[ExampleGenerator | dict],
        weights: Sequence[float] | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        validate_not_empty(generators, name="generators")
        self._generators = tuple(ExampleGenerator.resolve(generator) for generator in generators)
        self._weights = None if weights is None else to_tensor(weights).clone()
        self._probabilities = prepare_weights(self._weights, len(self._generators))

    def generate(
        self,
        size: Size,
        *,
        rng: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        if not size:
            msg = "size has to have at least one dimension (received an empty size)"
            raise ValueError(msg)
        if size[0] == 0:
            return self._generators[0].generate(size, rng=rng)
        indices = torch.multinomial(
            self._probabilities.to(get_generator_device(rng) or "cpu"),
            size[0],
            replacement=True,
            generator=rng,
        )
        pieces = []
        for i, generator in enumerate(self._generators):
            rows = (indices == i).nonzero().flatten()
            if rows.numel():
                pieces.append((rows, generator.generate((rows.numel(), *size[1:]), rng=rng)))
        keys = pieces[0][1].keys()
        if any(piece.keys() != keys for _, piece in pieces):
            msg = f"The generators have different keys: {[sorted(p.keys()) for _, p in pieces]}"
            raise KeyError(msg)
        return {key: _scatter_rows([(rows, piece[key]) for rows, piece in pieces]) for key in keys}


def _scatter_rows(pieces: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
    r"""Put the rows of several tensors at their positions.

    Args:
        pieces: The pairs ``(rows, values)`` where ``values[i]`` is the
            row ``rows[i]`` of the output. The positions have to cover
            all the rows of the output.

    Returns:
        The output tensor, whose data type is the promotion of the data
            types of the values.
    """
    first = pieces[0][1]
    dtype = first.dtype
    for _, values in pieces[1:]:
        dtype = torch.promote_types(dtype, values.dtype)
    num_rows = sum(rows.numel() for rows, _ in pieces)
    output = torch.empty((num_rows, *first.shape[1:]), dtype=dtype, device=first.device)
    for rows, values in pieces:
        output[rows] = values.to(dtype)
    return output
