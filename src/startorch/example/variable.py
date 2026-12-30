r"""Contain the example generator with a variable sequence length."""

from __future__ import annotations

from functools import partial

from startorch.utils.validation import validate_integer

__all__ = ["VariableLength"]

from typing import TYPE_CHECKING

from startorch.example.base import ExampleGenerator
from startorch.tensor.base import TensorGenerator, sample_int, validate_constant

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class VariableLength(ExampleGenerator):
    r"""Implement an example generator that draws the sequence length of a
    time series at each call.

    Args:
        generator: A time series generator or its configuration.
        seq_len: The sequence length: an integer, a tensor generator or
            its configuration.

    Raises:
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

    def __init__(
        self, generator: ExampleGenerator | dict, seq_len: TensorGenerator | dict | int
    ) -> None:
        super().__init__()
        self._generator = ExampleGenerator.resolve(generator)
        self._seq_len = TensorGenerator.resolve(seq_len)
        validate_constant(self._seq_len, partial(validate_integer, low=0), "seq_len")

    def generate(
        self,
        size: Size,
        *,
        rng: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        seq_len = sample_int(self._seq_len, rng, name="seq_len", low=0)
        return self._generator.generate((*size, seq_len), rng=rng)
