r"""Contain the point processes: the values are the times of the
events."""

from __future__ import annotations

from typing import Any

__all__ = ["HawkesProcess", "PoissonProcess"]

import torch
from coola.validation import validate_finite, validate_gt, validate_range
from typing_extensions import override

from startorch.core.expr import Ref, unwrap
from startorch.laws import Exponential
from startorch.op import Clamp, Exp, Log
from startorch.temporal.process import Process, Signal
from startorch.temporal.scan import prev
from startorch.utils.validation import validate_size


class PoissonProcess(Signal):
    r"""Implement a Poisson process: the values are the increasing times
    of the events.

    Args:
        rate: The mean number of events per unit of time, greater than 0.
        shape: The event shape of the values of a step.

    Raises:
        TypeError: if ``rate`` is not a number.
        ValueError: if ``rate`` is not greater than 0 or not finite.

    Example usage:

    ```pycon

    >>> from startorch.temporal import PoissonProcess
    >>> PoissonProcess().sample(4, length=10, rng=1).shape
    torch.Size([4, 10])

    ```
    """

    def __init__(self, *, rate: float = 1.0, shape: tuple[int, ...] = ()) -> None:
        super().__init__(shape=shape)
        validate_finite(rate, name="rate")
        validate_gt(rate, 0, name="rate")
        self._rate = float(rate)

    @override
    def generate(
        self, size: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        uniform = torch.rand(size, generator=generator, device=device)
        return (-torch.log1p(-uniform) / self._rate).cumsum(dim=1)


class HawkesProcess(Process):
    r"""Implement a Hawkes process with an exponential kernel: each event
    raises the rate of the next ones. The values are the times of the
    events.

    Args:
        baseline: The rate without events, greater than 0.
        branching: The mean number of events caused by an event, in
            ``[0, 1)``.
        decay: The speed at which the rate returns to the baseline,
            greater than 0.
        shape: The event shape of the values of a step.

    Raises:
        TypeError: if an argument is not a number.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.temporal import HawkesProcess
    >>> HawkesProcess().sample(4, length=10, rng=1).shape
    torch.Size([4, 10])

    ```
    """

    def __init__(
        self,
        *,
        baseline: float = 1.0,
        branching: float = 0.5,
        decay: float = 1.0,
        shape: tuple[int, ...] = (),
    ) -> None:
        for name, value in (("baseline", baseline), ("decay", decay)):
            validate_finite(value, name=name)
            validate_gt(value, 0, name=name)
        validate_finite(branching, name="branching")
        validate_range(branching, 0.0, 1.0, name="branching")
        if branching == 1:
            msg = "`branching` has to be lower than 1"
            raise ValueError(msg)
        shape = validate_size(shape, name="shape")
        baseline, branching, decay = float(baseline), float(branching), float(decay)
        # the next event of the baseline alone
        regular = Exponential(shape=shape) / baseline
        # the next event of the excitation alone, which does not exist if the value is infinite
        excitation = Clamp(min_value=1e-30)(prev("excitation"))
        remaining = 1.0 - decay * Exponential(shape=shape) / excitation
        excited = -Log()(Clamp(min_value=0.0)(remaining)) / decay
        args = {"baseline": baseline, "branching": branching, "decay": decay, "shape": shape}
        self._args = args
        super().__init__(
            init={"time": torch.zeros(shape), "excitation": torch.zeros(shape)},
            step={
                "regular": regular,
                # the minimum of the two times, also if ``excited`` is infinite
                "gap": Ref("regular") - Clamp(min_value=0.0)(Ref("regular") - excited),
                "time": prev("time") + Ref("gap"),
                "excitation": prev("excitation") * Exp()(-decay * Ref("gap")) + branching * decay,
            },
            output="time",
        )

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return unwrap(self._args)
