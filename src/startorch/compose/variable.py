r"""Contain the generator with a variable sequence length."""

from __future__ import annotations

__all__ = ["VariableLength"]

from typing import TYPE_CHECKING

from typing_extensions import override

from startorch.core.generator import Generator
from startorch.core.rng import split
from startorch.tensor.base import resolve_int, sample_int

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Data, Size


class VariableLength(Generator):
    r"""Implement a generator that draws the sequence length of a time
    series at each call.

    The sequence dimension is added after ``size``.

    Args:
        generator: A time series generator of tensors or of batches, its
            configuration or a number.
        seq_len: The sequence length: an integer, a tensor generator or
            its configuration.

    Raises:
        TypeError: if ``generator`` is not a generator or ``seq_len``
            does not give a tensor generator.
        ValueError: if the length is not an integer or is negative.

    Example usage:

    ```pycon

    >>> from startorch.compose import VariableLength
    >>> from startorch.example import Fields
    >>> from startorch.tensor import Integer
    >>> generator = VariableLength(Fields({"value": 1.0}), seq_len=Integer(2, 5))
    >>> generator.generate((2,))
    {'value': tensor([[...]])}

    ```
    """

    def __init__(
        self, generator: Generator | dict | float, seq_len: Generator | dict | int
    ) -> None:
        super().__init__()
        self._generator = Generator.resolve(generator)
        self._seq_len = resolve_int(seq_len, "seq_len", low=0)
        self.keys = self._generator.keys

    @override
    def _generate(self, size: Size, *, rng: torch.Generator | None) -> Data:
        streams = split(rng, ["seq_len", "generator"])
        seq_len = sample_int(self._seq_len, streams["seq_len"], name="seq_len", low=0)
        return self._generator.generate((*size, seq_len), rng=streams["generator"])
