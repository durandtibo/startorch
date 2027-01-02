r"""Contain the point processes: the values are the times of the
events."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, ClassVar

__all__ = [
    "HawkesProcess",
    "InhomogeneousPoissonProcess",
    "PoissonProcess",
    "QueueNetwork",
]

import torch
from coola.validation import validate_finite, validate_gt, validate_isinstance, validate_range
from typing_extensions import override

from startorch.core.expr import Ref, unwrap
from startorch.core.keys import sampling_dtype
from startorch.core.op import Op
from startorch.laws import Exponential
from startorch.ops import Clamp, Exp, Log
from startorch.processes.process import Process, Signal
from startorch.processes.scan import prev
from startorch.utils.mask import apply_masks
from startorch.utils.tensor import to_data_tensor
from startorch.utils.validation import validate_all_finite, validate_ndim, validate_size

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.density import DensityInputs
    from startorch.core.keys import Keys
    from startorch.core.var import Kind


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

    >>> from startorch.processes import PoissonProcess
    >>> PoissonProcess().sample(4, sizes={"time": 10}, rng=1).shape
    torch.Size([4, 10])

    ```
    """

    def __init__(self, *, rate: float = 1.0, shape: tuple[int, ...] = ()) -> None:
        super().__init__(shape=shape)
        validate_finite(rate, name="rate")
        validate_gt(rate, 0, name="rate")
        self._rate = float(rate)

    @override
    def log_density(self, value: torch.Tensor, inputs: DensityInputs) -> torch.Tensor:
        # the times between the events are independent and exponential
        gaps = value.diff(dim=1, prepend=torch.zeros_like(value[:, :1]))
        law = torch.distributions.Exponential(self._rate, validate_args=False)
        density = law.log_prob(gaps).where(gaps >= 0, -torch.inf)
        density = apply_masks(density, ("time",), inputs.context.masks)
        return density.reshape(len(density), math.prod(density.shape[1:])).sum(dim=1)

    @override
    def generate(self, size: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        uniform = keys.uniform(size)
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

    >>> from startorch.processes import HawkesProcess
    >>> HawkesProcess().sample(4, sizes={"time": 10}, rng=1).shape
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
            init={"time": 0.0, "excitation": 0.0},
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


class InhomogeneousPoissonProcess(Signal):
    r"""Implement a Poisson process whose rate changes with the time: the
    values are the increasing times of the events.

    It is sampled by thinning: candidates arrive at the rate
    ``max_rate``, and a candidate at the time ``t`` is kept with the
    probability ``intensity(t) / max_rate``.

    Args:
        intensity: The operation that gives the rate at each time, in
            ``[0, max_rate]``.
        max_rate: The highest rate, greater than 0.
        shape: The event shape of the values of a step.

    Raises:
        TypeError: if ``intensity`` is not an operation or ``max_rate``
            is not a number.
        ValueError: if ``max_rate`` is not valid, or at sampling if a
            rate is not in ``[0, max_rate]`` or the rate stays too low
            to give enough events.

    Example usage:

    ```pycon

    >>> from startorch.ops import Sigmoid
    >>> from startorch.processes import InhomogeneousPoissonProcess
    >>> process = InhomogeneousPoissonProcess(Sigmoid(), max_rate=1.0)
    >>> process.sample(4, sizes={"time": 10}, rng=1).shape
    torch.Size([4, 10])

    ```
    """

    # the candidates are drawn by chunks, so a shorter series is the start of a longer one
    _CHUNK: ClassVar[int] = 64
    _MAX_CHUNKS: ClassVar[int] = 10_000

    def __init__(self, intensity: Op, *, max_rate: float, shape: tuple[int, ...] = ()) -> None:
        super().__init__(shape=shape)
        validate_isinstance(intensity, Op, name="intensity")
        validate_finite(max_rate, name="max_rate")
        validate_gt(max_rate, 0, name="max_rate")
        self._intensity = intensity
        self._max_rate = float(max_rate)

    @override
    def generate(self, size: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        num_examples, length, *shape = size
        num_series = math.prod(shape)
        chunk_size = (num_examples, self._CHUNK, num_series)
        times = torch.zeros(num_examples, length, num_series, device=keys.device)
        count = torch.zeros(num_examples, num_series, dtype=torch.long, device=keys.device)
        now = torch.zeros(
            num_examples, num_series, dtype=sampling_dtype(keys.device), device=keys.device
        )
        for number in range(self._MAX_CHUNKS):
            if not (count < length).any():
                return times.reshape(size)
            chunk = keys.fork(str(number))
            gaps = -torch.log1p(-chunk.fork("gap").uniform(chunk_size)) / self._max_rate
            candidates = now.unsqueeze(1) + gaps.to(now.dtype).cumsum(dim=1)
            now = candidates[:, -1]
            rates = self._intensity.apply(candidates.to(times.dtype))
            if not ((rates >= 0) & (rates <= self._max_rate)).all():
                msg = f"The rates of `intensity` have to be in [0, {self._max_rate:g}]"
                raise ValueError(msg)
            accept = chunk.fork("accept").uniform(chunk_size) * self._max_rate < rates
            # the position of each accepted candidate among the events
            positions = count.unsqueeze(1) + accept.cumsum(dim=1) - 1
            keep = accept & (positions < length)
            rows, candidate, series = keep.nonzero(as_tuple=True)
            times[rows, positions[keep], series] = candidates[rows, candidate, series].to(times)
            count += accept.sum(dim=1)
        msg = "The rate of `intensity` is too low to give enough events"
        raise ValueError(msg)


class QueueNetwork(Signal):
    r"""Implement a network of queues with one server each, as the one
    of Jackson: the values are the number of customers of each queue
    every ``dt``.

    The customers arrive at each queue as a Poisson process, and the
    service times are exponential. After its service, a customer of the
    queue ``i`` goes to the queue ``j`` with the probability
    ``routing[i][j]``, or leaves with the remaining probability. The
    network starts empty, and the sampling is exact.

    Args:
        arrival_rates: The rate of the arrivals from outside of each
            queue, non-negative, of shape ``(num_queues,)``.
        service_rates: The rate of the server of each queue, greater
            than 0, of shape ``(num_queues,)``.
        routing: The probabilities of the moves, of shape
            ``(num_queues, num_queues)``, with rows of sum at most 1.
            ``None`` means that a customer leaves after its service.
        dt: The time between two observations, greater than 0.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.processes import QueueNetwork
    >>> network = QueueNetwork([1.0, 0.0], [2.0, 2.0], [[0.0, 0.5], [0.0, 0.0]])
    >>> network.sample(4, sizes={"time": 10}, rng=1).shape
    torch.Size([4, 10, 2])

    ```
    """

    kind: ClassVar[Kind] = "int"
    _CHUNK: ClassVar[int] = 64

    def __init__(
        self,
        arrival_rates: torch.Tensor | Sequence[float],
        service_rates: torch.Tensor | Sequence[float],
        routing: torch.Tensor | Sequence[Sequence[float]] | None = None,
        *,
        dt: float = 1.0,
    ) -> None:
        arrivals = to_data_tensor(arrival_rates).float()
        services = to_data_tensor(service_rates).float()
        validate_ndim(arrivals, 1, "arrival_rates")
        validate_ndim(services, 1, "service_rates")
        size = arrivals.numel()
        moves = (
            torch.zeros(size, size, device="cpu")
            if routing is None
            else to_data_tensor(routing).float()
        )
        validate_ndim(moves, 2, "routing")
        if size < 1 or services.numel() != size or moves.shape != (size, size):
            msg = (
                "`arrival_rates`, `service_rates` and `routing` have to have the same "
                "number of queues, at least 1"
            )
            raise ValueError(msg)
        validate_finite(dt, name="dt")
        validate_gt(dt, 0, name="dt")
        for name, values in (("arrival_rates", arrivals), ("routing", moves)):
            validate_all_finite(values, name)
            if (values < 0).any():
                msg = f"All the `{name}` values have to be non-negative"
                raise ValueError(msg)
        validate_all_finite(services, "service_rates")
        if (services <= 0).any():
            msg = "All the `service_rates` values have to be greater than 0"
            raise ValueError(msg)
        if (moves.sum(dim=1) > 1 + 1e-6).any():
            msg = "The rows of `routing` have to have a sum of at most 1"
            raise ValueError(msg)
        super().__init__(shape=(size,))
        self._arrival_rates = arrivals
        self._service_rates = services
        self._routing = moves
        self._dt = float(dt)

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return {
            "arrival_rates": self._arrival_rates,
            "service_rates": self._service_rates,
            "routing": self._routing,
            "dt": self._dt,
        }

    @override
    def generate(self, size: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        num_examples, length, num_queues = size
        events, rates = _queue_events(self._arrival_rates, self._service_rates, self._routing)
        events, rates = events.to(keys.device), rates.to(keys.device)
        # the change of each queue by each event
        deltas = _queue_changes(events, num_queues)
        # a server only works if its queue is not empty
        sources = events[:, 0].clamp(min=0)
        outside = events[:, 0] < 0
        state = torch.zeros(num_examples, num_queues, dtype=torch.long, device=keys.device)
        # the change of each queue at each observation
        changes = torch.zeros(num_examples, length + 1, num_queues, dtype=torch.long).to(state)
        now = torch.zeros(num_examples, dtype=sampling_dtype(keys.device), device=keys.device)
        end = length * self._dt
        number = 0
        while bool((now <= end).any()):
            uniform = keys.fork(str(number)).uniform((num_examples, self._CHUNK, 2))
            number += 1
            # the gaps for a total rate of 1
            gaps = (-torch.log1p(-uniform[..., 0])).unbind(dim=1)
            choices = uniform[..., 1].unbind(dim=1)
            for gap, choice in zip(gaps, choices, strict=True):
                active = rates * (outside | (state.index_select(1, sources) > 0))
                total = active.sum(dim=1)
                cumulative = active.cumsum(dim=-1).contiguous()
                # no event can happen in an empty network without arrivals
                now = now + (gap / total).where(total > 0, torch.inf).to(now.dtype)
                point = (choice * total).unsqueeze(1).contiguous()
                chosen = torch.searchsorted(cumulative, point, right=True).squeeze(1)
                chosen = chosen.clamp(max=len(events) - 1)
                # the first observation at or after the event
                step = (now / self._dt).ceil().clamp(1, length + 1).long() - 1
                change = deltas.index_select(0, chosen) * (now <= end).unsqueeze(1)
                state += change
                changes.scatter_add_(
                    1, step.view(-1, 1, 1).expand(-1, 1, num_queues), change.unsqueeze(1)
                )
        return changes[:, :length].cumsum(dim=1)


def _queue_events(
    arrivals: torch.Tensor, services: torch.Tensor, routing: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""List the events of a network of queues.

    Args:
        arrivals: The arrival rates, of shape ``(num_queues,)``.
        services: The service rates, of shape ``(num_queues,)``.
        routing: The probabilities of the moves.

    Returns:
        For each event, the queue that loses a customer and the one that
            gains one, ``-1`` for the outside, of shape
            ``(num_events, 2)``, and its rate, of shape
            ``(num_events,)``.
    """
    size = arrivals.numel()
    queues = torch.arange(size, device=arrivals.device)
    outside = torch.full_like(queues, -1)
    sources, targets = torch.meshgrid(queues, queues, indexing="ij")
    events = torch.stack(
        [
            torch.cat([outside, sources.flatten(), queues]),
            torch.cat([queues, targets.flatten(), outside]),
        ],
        dim=1,
    )
    leaving = (1.0 - routing.sum(dim=1)).clamp(min=0.0)
    rates = torch.cat([arrivals, (services.unsqueeze(1) * routing).flatten(), services * leaving])
    return events, rates


def _queue_changes(events: torch.Tensor, num_queues: int) -> torch.Tensor:
    r"""Compute the change of the number of customers of each queue by
    each event.

    Args:
        events: The queue that loses a customer and the one that gains
            one, ``-1`` for the outside, of shape ``(num_events, 2)``.
        num_queues: The number of queues.

    Returns:
        The changes, ``int64``, of shape ``(num_events, num_queues)``.
    """
    # the column 0 is the outside
    changes = torch.zeros(len(events), num_queues + 1, dtype=torch.long, device=events.device)
    ones = torch.ones_like(events[:, :1])
    changes.scatter_add_(1, events[:, :1] + 1, -ones)
    changes.scatter_add_(1, events[:, 1:] + 1, ones)
    return changes[:, 1:]
