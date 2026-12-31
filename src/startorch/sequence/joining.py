r"""Contain the generator that concatenates sequences over time."""

from __future__ import annotations

__all__ = ["Cat"]

from dataclasses import replace
from itertools import pairwise
from typing import TYPE_CHECKING

import torch

from startorch.core.domain import resolve
from startorch.core.field import as_field, merge_fields
from startorch.core.generator import Full, Generator, generate_tensor
from startorch.tensor.base import sample_int
from startorch.utils.domain import NON_NEGATIVE_INTEGER

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class Cat(Generator):
    r"""Implement a sequence generator that concatenates over time the
    segments of several generators.

    The change points are drawn once per call and shared by the whole
    batch. The segment ``i`` ends at the change point ``i``, which
    has to be between the previous change point and ``seq_len``.

    Args:
        generators: The N tensor generators or their configurations.
        changepoints: The N-1 change points: integers, tensor
            generators or their configurations.

    Raises:
        TypeError: if a generator or a change point does not give a tensor
            generator.
        ValueError: if the number of change points is not the number of
            generators minus 1, or if a change point is not an integer
            or is negative, if the constant change points decrease, or
            at generation if a change point is greater than
            ``seq_len`` or lower than the previous one.

    Example usage:

    ```pycon

    >>> from startorch.sequence import Cat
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
        if len(changepoints) != len(generators) - 1:
            msg = (
                "The number of change points has to be the number of generators minus 1 "
                f"but received {len(changepoints)} change points and {len(generators)} generators"
            )
            raise ValueError(msg)
        self._generators = tuple(Generator.resolve_tensor(generator) for generator in generators)
        self.spec = replace(merge_fields([as_field(g.spec) for g in self._generators]), time=True)
        self._changepoints = tuple(
            resolve(point, "changepoints", NON_NEGATIVE_INTEGER) for point in changepoints
        )
        constants = [point._value for point in self._changepoints if isinstance(point, Full)]
        if any(start > end for start, end in pairwise(constants)):
            msg = f"The change points cannot decrease (received constant values {constants})"
            raise ValueError(msg)

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        point_names = [f"changepoints.{i}" for i in range(len(self._changepoints))]
        names = [f"generators.{i}" for i in range(len(self._generators))]
        ends = []
        start = 0
        for name, changepoint in zip(point_names, self._changepoints, strict=True):
            value = sample_int(
                changepoint, stream.child(name), name="changepoints", domain=NON_NEGATIVE_INTEGER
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
        segments = []
        start = 0
        for name, generator, end in zip(names, self._generators, ends, strict=True):
            segments.append(
                generate_tensor(
                    generator,
                    (size[0], end - start, *size[2:]),
                    rng=stream.child(name),
                    device=device,
                )
            )
            start = end
        return torch.cat(segments, dim=1)
