r"""Contain the generator that concatenates sequences over time."""

from __future__ import annotations

__all__ = ["Cat"]

from itertools import pairwise
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_not_empty
from typing_extensions import override

from startorch import constants as ct
from startorch.core.domain import resolve
from startorch.core.field import add_time, merge_specs
from startorch.core.generator import Full, Generator, generate_batch, generate_tensor
from startorch.tensor.base import sample_int
from startorch.utils.domain import NON_NEGATIVE_INTEGER
from startorch.utils.keys import find_common_keys

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.stream import Stream
    from startorch.utils.typing import Data, Size


class Cat(Generator):
    r"""Implement a sequence generator that concatenates over time the
    segments of several generators.

    The generators make tensors, or batches with the same keys, whose
    values are concatenated key by key. The change points are drawn
    once per call and shared by the whole batch. The segment ``i`` ends
    at the change point ``i``, which has to be between the previous
    change point and ``seq_len``. The values of a time key are
    concatenated as the others, so they are not sorted.

    Args:
        generators: The N generators, all of tensors or all of batches,
            or their configurations.
        changepoints: The N-1 change points: integers, tensor
            generators or their configurations.

    Raises:
        TypeError: if the generators of tensors and of batches are
            mixed, or a change point does not give a tensor generator.
        KeyError: if the generators of batches create different keys.
        ValueError: if there is no generator, the number of change
            points is not the number of generators minus 1, a change
            point is not an integer or is negative, the constant change
            points decrease, or the batches have a padding mask. At
            generation, if a change point is greater than ``seq_len``
            or lower than the previous one, or the generators create
            different feature shapes.

    Example usage:

    ```pycon

    >>> from startorch.compose import Cat
    >>> generator = Cat([0.0, 1.0], changepoints=[2])
    >>> generator.generate((2, 6))
    tensor([[0., 0., 1., 1., 1., 1.],
            [0., 0., 1., 1., 1., 1.]])

    ```
    """

    min_ndim = 2

    def __init__(
        self,
        generators: Sequence[Generator | dict | float],
        changepoints: Sequence[Generator | dict | int],
    ) -> None:
        super().__init__()
        validate_not_empty(generators, name="generators")
        if len(changepoints) != len(generators) - 1:
            msg = (
                "The number of change points has to be the number of generators minus 1 "
                f"but received {len(changepoints)} change points and {len(generators)} generators"
            )
            raise ValueError(msg)
        self._generators = tuple(Generator.resolve(generator) for generator in generators)
        keys = [generator.keys for generator in self._generators]
        batches = [item for item in keys if item is not None]
        if batches and len(batches) != len(keys):
            msg = "`generators` cannot mix generators of tensors and of batches"
            raise TypeError(msg)
        if batches:
            find_common_keys(batches)  # the batches have the same keys
            if ct.MASK in batches[0]:
                msg = (
                    "Batches with a padding mask cannot be concatenated "
                    f"(they have the key {ct.MASK!r})"
                )
                raise ValueError(msg)
        self.spec = add_time(merge_specs([g.spec for g in self._generators]), "Cat")
        self._changepoints = tuple(
            resolve(point, "changepoints", NON_NEGATIVE_INTEGER) for point in changepoints
        )
        constants = [point._value for point in self._changepoints if isinstance(point, Full)]
        if any(start > end for start, end in pairwise(constants)):
            msg = f"The change points cannot decrease (received constant values {constants})"
            raise ValueError(msg)

    @override
    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> Data:
        ends = []
        start = 0
        for i, changepoint in enumerate(self._changepoints):
            value = sample_int(
                changepoint,
                stream.child(f"changepoints.{i}"),
                name="changepoints",
                domain=NON_NEGATIVE_INTEGER,
            )
            if not start <= value <= size[1]:
                msg = (
                    f"A change point has to be in [{start}, {size[1]}], between the previous "
                    f"change point and seq_len (received {value})"
                )
                raise ValueError(msg)
            start = value
            ends.append(start)
        ends.append(size[1])
        sizes = []
        start = 0
        for end in ends:
            sizes.append((size[0], end - start, *size[2:]))
            start = end
        children = [
            (generator, segment, stream.child(f"generators.{i}"))
            for i, (generator, segment) in enumerate(zip(self._generators, sizes, strict=True))
        ]
        if self.keys is None:
            return _concat_over_time(
                [generate_tensor(g, seg, rng=rng, device=device) for g, seg, rng in children],
                "tensor",
            )
        batches = [generate_batch(g, seg, rng=rng, device=device) for g, seg, rng in children]
        return {key: _concat_over_time([batch[key] for batch in batches], key) for key in self.keys}


def _concat_over_time(values: Sequence[torch.Tensor], name: str) -> torch.Tensor:
    r"""Concatenate tensors along their time axis.

    Args:
        values: The tensors, of shape ``(batch, seq, *feature)``.
        name: The name of the values, for the error message.

    Returns:
        The concatenated tensor.

    Raises:
        ValueError: if the feature shapes differ.
    """
    shapes = [tuple(value.shape[2:]) for value in values]
    if len(set(shapes)) > 1:
        msg = f"The generators create different feature shapes for {name!r}: {shapes}"
        raise ValueError(msg)
    return torch.cat(list(values), dim=1)
