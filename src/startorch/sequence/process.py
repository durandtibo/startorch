r"""Contain the generators of the event times of point processes."""

from __future__ import annotations

__all__ = ["HawkesProcess", "PoissonProcess"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_gt, validate_range

from startorch.core.field import Field
from startorch.core.generator import Generator

if TYPE_CHECKING:
    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class PoissonProcess(Generator):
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

    spec = Field("float", (), time=True)

    min_ndim = 2

    def __init__(self, *, rate: float = 1.0) -> None:
        super().__init__()
        validate_finite(rate, name="rate")
        validate_gt(rate, 0, name="rate")
        self._rate = float(rate)

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        uniform = torch.rand(size, generator=stream.torch(device), device=device)
        return (-torch.log1p(-uniform) / self._rate).cumsum(dim=1)


class HawkesProcess(Generator):
    r"""Implement a sequence generator of the event times of Hawkes
    processes with an exponential kernel, whose events make other events
    more likely.

    The intensity at the time ``t`` is
    ``baseline + sum(branching * decay * exp(-decay * (t - t_i)))`` over
    the previous events ``t_i``. ``branching`` is the mean number of
    events that one event causes. Each sequence is the increasing times
    of the first ``seq_len`` events of a process that starts at time 0
    without history. The times are sampled exactly, one by one in a
    Python loop (Dassios and Zhao, 2013).

    Args:
        baseline: The intensity without previous events, greater than 0.
        branching: The branching ratio, in ``[0, 1)``. 0 gives a Poisson
            process.
        decay: The rate of the decay of the excitation, greater than 0.

    Raises:
        TypeError: if a parameter is not a number.
        ValueError: if a parameter is not finite or not in its range.

    Example usage:

    ```pycon

    >>> from startorch.sequence import HawkesProcess
    >>> HawkesProcess().generate((2, 5))
    tensor([[...]])

    ```
    """

    spec = Field("float", (), time=True)

    min_ndim = 2

    def __init__(
        self, *, baseline: float = 1.0, branching: float = 0.5, decay: float = 1.0
    ) -> None:
        super().__init__()
        for name, value in (("baseline", baseline), ("decay", decay)):
            validate_finite(value, name=name)
            validate_gt(value, 0, name=name)
        validate_finite(branching, name="branching")
        validate_range(branching, 0.0, 1.0, high_inclusive=False, name="branching")
        self._baseline = float(baseline)
        self._branching = float(branching)
        self._decay = float(decay)

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        uniform = torch.rand((*size, 2), generator=stream.torch(device), device=device)
        # standard exponential values
        exponential = -torch.log1p(-uniform)
        times = uniform.new_empty(size)
        time = torch.zeros_like(times[:, :1]).squeeze(1)
        # the intensity above the baseline, just after the last event
        excitation = torch.zeros_like(time)
        for t in range(size[1]):
            gap = exponential[:, t, ..., 0] / self._baseline
            # the next event of the excitation alone, which may not exist
            remaining = 1.0 - self._decay * exponential[:, t, ..., 1] / excitation
            excited = torch.where(remaining > 0, -remaining.log() / self._decay, torch.inf)
            gap = torch.minimum(gap, excited)
            time = time + gap
            times[:, t] = time
            excitation = excitation * torch.exp(-self._decay * gap) + self._branching * self._decay
        return times
