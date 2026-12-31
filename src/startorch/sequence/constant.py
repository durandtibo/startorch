r"""Contain the generator of sequences that are constant over time."""

from __future__ import annotations

__all__ = ["Constant"]

from dataclasses import replace
from typing import TYPE_CHECKING

from startorch.core.field import as_field
from startorch.core.generator import Generator, generate_tensor

if TYPE_CHECKING:
    import torch

    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class Constant(Generator):
    r"""Implement a sequence generator whose values do not change over
    time.

    Args:
        generator: A tensor generator, or its configuration, that
            creates the value of each sequence. It is called with the
            size ``(batch_size, 1, *)``.

    Raises:
        TypeError: if ``generator`` does not give a tensor generator.

    Example usage:

    ```pycon

    >>> from startorch.sequence import Constant
    >>> from startorch.tensor import Uniform
    >>> generator = Constant(Uniform())
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    min_ndim = 2

    def __init__(self, generator: Generator | dict | float) -> None:
        super().__init__()
        self._generator = Generator.resolve_tensor(generator)
        self.spec = replace(as_field(self._generator.spec), time=True)

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        values = generate_tensor(
            self._generator, (size[0], 1, *size[2:]), rng=stream, device=device
        )
        return values.expand(size).clone()
