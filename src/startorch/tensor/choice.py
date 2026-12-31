r"""Contain the tensor generator that implements a mixture."""

from __future__ import annotations

from coola.validation import validate_not_empty

__all__ = ["Choice"]

from typing import TYPE_CHECKING

from startorch.core.generator import Generator, generate_tensor
from startorch.core.rng import split
from startorch.utils.mixture import combine_rows, sample_rows, to_probabilities
from startorch.utils.tensor import to_data_tensor

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from startorch.utils.typing import Size


class Choice(Generator):
    r"""Implement a tensor generator that selects one tensor generator
    for each example (dimension 0).

    The indices are drawn, then each generator creates the examples it
    was chosen for. The indices and each generator have their own random
    streams, named by the position of the generator. Every generator is
    called, with 0 rows if it was not selected, so the data type of the
    output does not depend on the draws.

    ``generate`` needs a ``size`` with at least 1 dimension.

    Args:
        generators: The tensor generators or their configurations.
        weights: The weight of each generator. ``None`` means that all
            the generators have the same weight.

    Raises:
        TypeError: if a generator does not give a tensor generator.
        ValueError: if ``generators`` is empty, the weights are not
            valid, or the generators create different trailing shapes.

    Example usage:

    ```pycon

    >>> from startorch.core import Full

    >>> from startorch.tensor import Choice
    >>> generator = Choice([Full(0.0), Full(1.0)], weights=[1.0, 3.0])
    >>> generator.generate((4, 3))
    tensor([[...]])

    ```
    """

    min_ndim = 1

    def __init__(
        self,
        generators: Sequence[Generator | dict | float],
        *,
        weights: Sequence[float] | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        validate_not_empty(generators, name="generators")
        self._generators = tuple(Generator.resolve_tensor(generator) for generator in generators)
        self._weights = None if weights is None else to_data_tensor(weights).clone()
        self._probabilities = to_probabilities(self._weights, len(self._generators))

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        streams = split(rng, ["index", *(str(i) for i in range(len(self._generators)))])
        rows = sample_rows(self._probabilities, size[0], rng=streams["index"])
        pieces = [
            generate_tensor(generator, (index.numel(), *size[1:]), rng=streams[str(i)])
            for i, (generator, index) in enumerate(zip(self._generators, rows, strict=True))
        ]
        return combine_rows(rows, pieces)
