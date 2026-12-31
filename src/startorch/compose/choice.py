r"""Contain the generator that mixes several generators."""

from __future__ import annotations

__all__ = ["Choice"]

from typing import TYPE_CHECKING

from coola.validation import validate_not_empty
from typing_extensions import override

from startorch.core.field import merge_specs
from startorch.core.generator import Generator
from startorch.utils.data import map_data
from startorch.utils.keys import find_common_keys
from startorch.utils.mixture import combine_rows, sample_rows, to_probabilities
from startorch.utils.tensor import to_data_tensor

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from startorch.core.stream import Stream
    from startorch.utils.typing import Data, Size


class Choice(Generator):
    r"""Implement a generator that draws one generator per row (dimension
    0).

    Each generator creates the rows it was chosen for. Every generator
    is called, with 0 rows if it was not selected, so the keys and data
    types of the output do not depend on the draws.

    ``generate`` needs a ``size`` with at least 1 dimension.

    Args:
        generators: The generators or their configurations: all
            generators of tensors (a number is accepted), or all
            generators of batches with the same keys.
        weights: The weight of each generator. ``None`` means the same
            weight for all of them.

    Raises:
        TypeError: if a generator has not the right type, or generators
            of tensors and of batches are mixed.
        ValueError: if there is no generator, the weights are not valid,
            the size is empty or the generators create different trailing
            shapes.
        KeyError: if the generators create different keys.

    Example usage:

    ```pycon

    >>> from startorch.compose import Choice
    >>> from startorch.example import Graph
    >>> Choice([0.0, 1.0]).generate((4,))
    tensor([...])
    >>> Choice([Graph({"a": 0.0}), Graph({"a": 1.0})]).generate((4,))
    {'a': tensor([...])}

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
        self._generators = tuple(Generator.resolve(generator) for generator in generators)
        keys = [generator.keys for generator in self._generators]
        batches = [item for item in keys if item is not None]
        if batches and len(batches) != len(keys):
            msg = "`generators` cannot mix generators of tensors and of batches"
            raise TypeError(msg)
        if batches:
            find_common_keys(batches)  # the batches have the same keys
        self.spec = merge_specs([generator.spec for generator in self._generators])
        self._weights = None if weights is None else to_data_tensor(weights).clone()
        self._probabilities = to_probabilities(self._weights, len(self._generators))

    @override
    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> Data:
        rows = sample_rows(self._probabilities, size[0], rng=stream.child("index").torch(device))
        pieces = [
            generator.generate((index.numel(), *size[1:]), rng=stream.child(str(i)), device=device)
            for i, (generator, index) in enumerate(zip(self._generators, rows, strict=True))
        ]
        return map_data(lambda *values: combine_rows(rows, values), *pieces)
