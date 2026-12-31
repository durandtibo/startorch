r"""Contain the example generator with a variable sequence length."""

from __future__ import annotations

__all__ = ["VariableLength"]

from typing import TYPE_CHECKING

from startorch.core.generator import Generator, generate_batch
from startorch.core.rng import split
from startorch.tensor.base import resolve_int, sample_int

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class VariableLength(Generator):
    r"""Implement an example generator that draws the sequence length of a
    time series at each call.

    Args:
        generator: A time series generator or its configuration.
        seq_len: The sequence length: an integer, a tensor generator or
            its configuration.

    Raises:
        TypeError: if ``generator`` is not an example generator or
            ``seq_len`` does not give a tensor generator.
        ValueError: if the length is not an integer or is negative.

    Example usage:

    ```pycon

    >>> from startorch.example import Fields, VariableLength
    >>> from startorch.tensor import Integer
    >>> generator = VariableLength(Fields({"value": 1.0}), seq_len=Integer(2, 5))
    >>> generator.generate((2,))
    {'value': tensor([[...]])}

    ```
    """

    def __init__(self, generator: Generator | dict, seq_len: Generator | dict | int) -> None:
        super().__init__()
        self._generator = Generator.resolve_batch(generator)
        self._seq_len = resolve_int(seq_len, "seq_len", low=0)
        self.keys = self._generator.keys or ()

    def _generate(
        self,
        size: Size,
        *,
        rng: torch.Generator | None,
    ) -> dict[str, torch.Tensor]:
        streams = split(rng, ["seq_len", "generator"])
        seq_len = sample_int(self._seq_len, streams["seq_len"], name="seq_len", low=0)
        return generate_batch(self._generator, (*size, seq_len), rng=streams["generator"])
