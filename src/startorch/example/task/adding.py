r"""Contain the example generator of the adding task."""

from __future__ import annotations

__all__ = ["Adding"]

from typing import TYPE_CHECKING

import torch

from startorch import constants as ct
from startorch.core.field import Field
from startorch.core.generator import Generator

if TYPE_CHECKING:
    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class Adding(Generator):
    r"""Implement the example generator of the adding task, which tests
    long-range dependencies.

    ``input``, of shape ``(batch_size, seq_len, 2)``, has a value
    uniform in ``[0, 1)`` and a marker at each step. The marker is 1 at
    two steps, one uniform in each half of the sequence, and 0
    elsewhere. ``target``, of shape ``(batch_size,)``, is the sum of the
    two marked values. ``size`` is ``(batch_size, seq_len)`` with
    ``seq_len >= 2``.

    Raises:
        ValueError: at generation, if ``size`` does not have 2
            dimensions or ``seq_len`` is lower than 2.

    Example usage:

    ```pycon

    >>> from startorch.example.task import Adding
    >>> Adding().generate((2, 6))
    {'input': tensor([[[...]]]), 'target': tensor([...])}

    ```
    """

    min_ndim = 2
    max_ndim = 2

    def __init__(self) -> None:
        super().__init__()
        self.spec = {
            ct.INPUT: Field("float", (2,), time=True),
            ct.TARGET: Field("float", (), time=False),
        }

    def _generate(
        self, size: Size, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        if size[1] < 2:
            msg = f"`size` has to be (batch_size, seq_len >= 2) (received {tuple(size)})"
            raise ValueError(msg)
        batch_size, seq_len = size
        values = torch.rand(
            batch_size, seq_len, generator=stream.child("values").torch(device), device=device
        )
        uniform = torch.rand(
            batch_size, 2, generator=stream.child("positions").torch(device), device=device
        )
        half = seq_len // 2
        lengths = uniform.new_tensor([half, seq_len - half])
        positions = (uniform * lengths).long() + torch.tensor([0, half], device=device)
        markers = torch.zeros_like(values).scatter_(1, positions, 1.0)
        return {
            ct.INPUT: torch.stack([values, markers], dim=2),
            ct.TARGET: values.gather(1, positions).sum(dim=1),
        }
