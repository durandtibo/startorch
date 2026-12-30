r"""Contain the base class of the sequence generators."""

from __future__ import annotations

__all__ = ["SequenceGenerator"]

from typing import ClassVar

from startorch.tensor.base import TensorGenerator


class SequenceGenerator(TensorGenerator):
    r"""Define the base class of the generators that need a time axis.

    The size is ``(batch_size, seq_len, *)``: it has at least 2
    dimensions. A child class implements ``_generate``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.sequence import SequenceGenerator
    >>> class Zeros(SequenceGenerator):
    ...     def _generate(self, size, *, rng):
    ...         return torch.zeros(size)
    ...
    >>> Zeros().generate((2, 3))
    tensor([[0., 0., 0.],
            [0., 0., 0.]])

    ```
    """

    _min_ndim: ClassVar[int] = 2
