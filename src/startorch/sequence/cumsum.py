r"""Contain the generator of cumulative sums over time."""

from __future__ import annotations

__all__ = ["Cumsum"]

from dataclasses import replace
from typing import TYPE_CHECKING

from startorch.core.field import as_field
from startorch.core.generator import Generator, generate_tensor

if TYPE_CHECKING:
    import torch

    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class Cumsum(Generator):
    r"""Implement a sequence generator that computes the cumulative sum
    over time of the values of a generator.

    Args:
        generator: A tensor generator or its configuration.

    Raises:
        TypeError: if ``generator`` does not give a tensor generator.

    Example usage:

    ```pycon

    >>> from startorch.sequence import Cumsum
    >>> generator = Cumsum(1.0)
    >>> generator.generate((2, 4))
    tensor([[1., 2., 3., 4.],
            [1., 2., 3., 4.]])

    ```
    """

    min_ndim = 2

    def __init__(self, generator: Generator | dict | float) -> None:
        super().__init__()
        self._generator = Generator.resolve_tensor(generator)
        child = as_field(self._generator.spec)
        # the sum of booleans counts them
        kind = "int" if child.kind == "bool" else child.kind
        self.spec = replace(child, kind=kind, time=True)

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        return generate_tensor(self._generator, size, rng=stream, device=device).cumsum(dim=1)
