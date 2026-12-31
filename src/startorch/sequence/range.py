r"""Contain the generator of time indices."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["Arange"]

import torch
from typing_extensions import override

from startorch.core.field import Field
from startorch.core.generator import Generator

if TYPE_CHECKING:
    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class Arange(Generator):
    r"""Implement a sequence generator whose values are the time steps
    ``0, 1, ..., seq_len - 1``.

    It is deterministic: the random number generator has no effect.

    Example usage:

    ```pycon

    >>> from startorch.sequence import Arange
    >>> generator = Arange()
    >>> generator
    Arange(...)
    >>> generator.generate((2, 6))
    tensor([[0, 1, 2, 3, 4, 5],
            [0, 1, 2, 3, 4, 5]])

    ```
    """

    spec = Field("int", (), time=True)

    min_ndim = 2

    @override
    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        values = torch.arange(size[1], device=device)
        return values.view(1, size[1], *(1,) * (len(size) - 2)).expand(size).clone()
