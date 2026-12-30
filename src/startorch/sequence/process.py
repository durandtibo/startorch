r"""Contain the generators of the event times of point processes."""

from __future__ import annotations

__all__ = ["PoissonProcess"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_gt

from startorch.sequence.base import SequenceGenerator
from startorch.utils.device import get_device

if TYPE_CHECKING:
    from startorch.utils.typing import Size


class PoissonProcess(SequenceGenerator):
    r"""Implement a sequence generator of the event times of homogeneous
    Poisson processes.

    Each sequence is the increasing times of the first ``seq_len``
    events of a process that starts at time 0: the times between two
    events are independent exponential values of mean ``1 / rate``.

    Args:
        rate: The mean number of events by unit of time, greater than
            0.

    Raises:
        TypeError: if ``rate`` is not a number.
        ValueError: if ``rate`` is not finite or not greater than 0.

    Example usage:

    ```pycon

    >>> from startorch.sequence import PoissonProcess
    >>> PoissonProcess(rate=2.0).generate((2, 5))
    tensor([[...]])

    ```
    """

    def __init__(self, *, rate: float = 1.0) -> None:
        super().__init__()
        validate_finite(rate, name="rate")
        validate_gt(rate, 0, name="rate")
        self._rate = float(rate)

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        uniform = torch.rand(size, generator=rng, device=get_device(rng))
        return (-torch.log1p(-uniform) / self._rate).cumsum(dim=1)
