r"""Contain the example generator that mixes several generators."""

from __future__ import annotations

from coola.validation import validate_not_empty

__all__ = ["Choice"]

from typing import TYPE_CHECKING, ClassVar

from startorch.core.rng import split
from startorch.example.base import ExampleGenerator
from startorch.utils.mixture import combine_rows, sample_rows, to_probabilities
from startorch.utils.tensor import to_data_tensor

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from startorch.utils.typing import Size


class Choice(ExampleGenerator):
    r"""Implement an example generator that draws one generator per
    example (dimension 0).

    Each generator creates the rows it was chosen for. Every generator
    is called, with 0 rows if it was not selected, so the keys and data
    types of the output do not depend on the draws.

    ``generate`` needs a ``size`` with at least 1 dimension.

    Args:
        generators: The example generators or their configurations. They
            have to create the same keys.
        weights: The weight of each generator. ``None`` means the same
            weight for all of them.

    Raises:
        TypeError: if a generator is not an example generator.
        ValueError: if there is no generator, the weights are not valid,
            the size is empty or the generators create different trailing
            shapes.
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

    _min_ndim: ClassVar[int] = 1

    def __init__(
        self,
        generators: Sequence[ExampleGenerator | dict],
        *,
        weights: Sequence[float] | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        validate_not_empty(generators, name="generators")
        self._generators = tuple(ExampleGenerator.resolve(generator) for generator in generators)
        self._weights = None if weights is None else to_data_tensor(weights).clone()
        self._probabilities = to_probabilities(self._weights, len(self._generators))

    def _generate(
        self,
        size: Size,
        *,
        rng: torch.Generator | None,
    ) -> dict[str, torch.Tensor]:
        streams = split(rng, ["index", *(str(i) for i in range(len(self._generators)))])
        rows = sample_rows(self._probabilities, size[0], rng=streams["index"])
        pieces = [
            generator.generate((index.numel(), *size[1:]), rng=streams[str(i)])
            for i, (generator, index) in enumerate(zip(self._generators, rows, strict=True))
        ]
        keys = pieces[0].keys()
        if any(piece.keys() != keys for piece in pieces):
            msg = f"The generators have different keys: {[sorted(p.keys()) for p in pieces]}"
            raise KeyError(msg)
        return {key: combine_rows(rows, [piece[key] for piece in pieces]) for key in keys}
