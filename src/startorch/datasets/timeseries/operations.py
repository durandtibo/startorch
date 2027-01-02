r"""Contain the series of operations research: a queue and an
inventory."""

from __future__ import annotations

__all__ = ["inventory", "queue"]


from coola.validation import validate_finite, validate_ge, validate_gt, validate_int

from startorch.core.expr import Ref
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.laws import Exponential, Poisson
from startorch.ops import Clamp, LessEqual, Select, Stack, Where
from startorch.processes import Scan, lags, prev


@recipe(difficulty=("arrival_rate", "service_rate"), budget_ms=10.0, defaults={"time": 100})
def queue(*, arrival_rate: float = 0.8, service_rate: float = 1.0) -> Model:
    r"""Implement a queue with one server, first in first out, with
    exponential times between arrivals and service times (M/M/1).

    The waiting times follow the Lindley recursion
    ``waiting[t] = max(0, waiting[t-1] + service[t-1] - inter_arrival[t])``,
    and the first customer finds the queue empty. The keys
    ``'inter_arrival_time'``, ``'service_time'`` and ``'waiting_time'``
    have the shape ``(num_examples, length)``, one step for each customer.
    The queue is stable if the service rate is greater than the arrival
    rate.

    Args:
        arrival_rate: The mean number of arrivals per unit of time,
            greater than 0.
        service_rate: The mean number of services per unit of time of a
            busy server, greater than 0.

    Raises:
        TypeError: if a rate is not a number.
        ValueError: if a rate is not finite and greater than 0.

    Example usage:

    ```pycon

    >>> from startorch.datasets.timeseries import queue
    >>> sorted(queue().sample(2, sizes={"time": 5}, rng=1))
    ['inter_arrival_time', 'service_time', 'waiting_time']

    ```
    """
    for name, value in (("arrival_rate", arrival_rate), ("service_rate", service_rate)):
        validate_finite(value, name=name)
        validate_gt(value, 0, name=name)
    arrival_rate = float(arrival_rate)
    service_rate = float(service_rate)
    variables = {
        "inter_arrival_time": Exponential(arrival_rate, axes="time"),
        "service_time": Exponential(service_rate, axes="time"),
        "waiting_time": Scan(
            init={"waiting": 0.0, "service": 0.0},
            step={
                "waiting": Clamp(min_value=0.0)(
                    prev("waiting") + prev("service") - Ref("inter_arrival_time")
                ),
                "service": Ref("service_time") * 1.0,
            },
            output="waiting",
        ),
    }
    return Model(
        variables,
        outputs=["inter_arrival_time", "service_time", "waiting_time"],
        roles={"inter_arrival_time": "input", "service_time": "input", "waiting_time": "target"},
    )


@recipe(
    difficulty=("lead_time",),
    budget_ms=25.0,
    defaults={"time": 100},
    no_density={"demand": "an operation changes the kind of its random input"},
)
def inventory(
    *,
    reorder_point: int = 20,
    order_up_to: int = 60,
    demand_rate: float = 5.0,
    lead_time: int = 3,
) -> Model:
    r"""Implement the stock of an item managed with an ``(s, S)`` policy,
    with a Poisson demand.

    At each step, the order placed ``lead_time`` steps ago arrives, then
    the demand is served from the stock, and the demand that cannot be
    served is lost. Then, if the stock plus the ordered units that have
    not arrived is lower or equal to ``reorder_point``, an order brings
    it to ``order_up_to``. The stock starts at ``order_up_to``. The keys
    ``'demand'``, ``'stock'`` and ``'order'`` have the shape
    ``(num_examples, length)``, with the stock at the end of the step.

    Args:
        reorder_point: ``s``, non-negative.
        order_up_to: ``S``, greater than ``reorder_point``.
        demand_rate: The mean demand of a step, greater than 0.
        lead_time: The number of steps before an order arrives, at
            least 1.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.timeseries import inventory
    >>> sorted(inventory().sample(2, sizes={"time": 5}, rng=1))
    ['demand', 'order', 'stock']

    ```
    """
    for name, value in (
        ("reorder_point", reorder_point),
        ("order_up_to", order_up_to),
        ("lead_time", lead_time),
    ):
        validate_int(value, name=name)
    validate_ge(reorder_point, 0, name="reorder_point")
    validate_gt(order_up_to, reorder_point, name="order_up_to")
    validate_ge(lead_time, 1, name="lead_time")
    validate_finite(demand_rate, name="demand_rate")
    validate_gt(demand_rate, 0, name="demand_rate")
    reorder_point = int(reorder_point)
    demand_rate = float(demand_rate)
    lead_time = int(lead_time)
    level = float(int(order_up_to))
    position = Ref("stock") + Ref("pipeline")
    step = {
        "arrival": Select(lead_time - 1)(lags("order", lead_time)),
        "stock": Clamp(min_value=0.0)(prev("stock") + Ref("arrival") - Ref("demand")),
        # the units ordered before this step that have not arrived
        "pipeline": prev("pipeline") + prev("order") - Ref("arrival"),
        "order": Where()(
            LessEqual()(position, float(reorder_point)),
            level - position,
            0.0,
        ),
        "record": Stack()("stock", "order"),
    }
    variables = {
        "demand": Poisson(demand_rate, axes="time") * 1.0,
        "record": Scan(
            init={
                "stock": level,
                "pipeline": 0.0,
                "order": 0.0,
            },
            step=step,
            output="record",
        ),
        "stock": Select(0)("record"),
        "order": Select(1)("record"),
    }
    return Model(
        variables,
        outputs=["demand", "stock", "order"],
        roles={"demand": "input", "stock": "input", "order": "target"},
    )
