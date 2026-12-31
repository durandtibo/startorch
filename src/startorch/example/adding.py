r"""Contain the example generator of the adding task."""

from __future__ import annotations

__all__ = ["Adding"]

from typing import TYPE_CHECKING, ClassVar

import torch

from startorch import constants as ct
from startorch.core.rng import split
from startorch.example.base import ExampleGenerator
from startorch.utils.device import get_device

if TYPE_CHECKING:
    from startorch.utils.typing import Size


class Adding(ExampleGenerator):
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

    >>> from startorch.example import Adding
    >>> Adding().generate((2, 6))
    {'input': tensor([[[...]]]), 'target': tensor([...])}

    ```
    """

    _min_ndim: ClassVar[int] = 2

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> dict[str, torch.Tensor]:
        if len(size) != 2 or size[1] < 2:
            msg = f"`size` has to be (batch_size, seq_len >= 2) (received {tuple(size)})"
            raise ValueError(msg)
        batch_size, seq_len = size
        device = get_device(rng)
        streams = split(rng, ["values", "positions"])
        values = torch.rand(batch_size, seq_len, generator=streams["values"], device=device)
        uniform = torch.rand(batch_size, 2, generator=streams["positions"], device=device)
        half = seq_len // 2
        lengths = uniform.new_tensor([half, seq_len - half])
        positions = (uniform * lengths).long() + torch.tensor([0, half], device=device)
        markers = torch.zeros_like(values).scatter_(1, positions, 1.0)
        return {
            ct.INPUT: torch.stack([values, markers], dim=2),
            ct.TARGET: values.gather(1, positions).sum(dim=1),
        }
