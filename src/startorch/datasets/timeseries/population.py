r"""Contain the dynamics of populations: predators and preys, and
epidemics."""

from __future__ import annotations

__all__ = ["SIR", "LotkaVolterra", "LotkaVolterraStep", "SIRStep"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_finite, validate_ge, validate_gt, validate_range
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import Constant, Ref
from startorch.datasets.base import DatasetModel, add_noise
from startorch.datasets.timeseries.ode import ODEStep
from startorch.laws import Uniform
from startorch.ops import Concat
from startorch.processes import Scan, prev
from startorch.utils.validation import validate_noise_std

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class LotkaVolterraStep(ODEStep):
    r"""Implement a time step of the Lotka-Volterra system, whose states
    are ``(prey, predator)``.

    Args:
        alpha: The growth rate of the preys.
        beta: The rate of predation.
        delta: The growth rate of the predators for each prey.
        gamma: The death rate of the predators.
        dt: The time of a step.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.timeseries.population import LotkaVolterraStep
    >>> step = LotkaVolterraStep(alpha=1.0, beta=1.0, delta=1.0, gamma=1.0, dt=0.1)
    >>> step.apply(torch.ones(2))
    tensor([1., 1.])

    ```
    """

    def __init__(self, *, alpha: float, beta: float, delta: float, gamma: float, dt: float) -> None:
        super().__init__(dt=dt)
        self._alpha = alpha
        self._beta = beta
        self._delta = delta
        self._gamma = gamma

    @override
    def derivative(self, state: torch.Tensor) -> torch.Tensor:
        prey, predator = state.unbind(dim=-1)
        return torch.stack(
            [
                prey * (self._alpha - self._beta * predator),
                predator * (self._delta * prey - self._gamma),
            ],
            dim=-1,
        )


class SIRStep(ODEStep):
    r"""Implement a time step of the SIR epidemic model, whose states are
    the fractions ``(susceptible, infected, recovered)``.

    Args:
        beta: The rate of infection.
        gamma: The rate of recovery.
        dt: The time of a step.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.timeseries.population import SIRStep
    >>> SIRStep(beta=0.3, gamma=0.1, dt=1.0).apply(torch.tensor([1.0, 0.0, 0.0]))
    tensor([1., 0., 0.])

    ```
    """

    def __init__(self, *, beta: float, gamma: float, dt: float) -> None:
        super().__init__(dt=dt)
        self._beta = beta
        self._gamma = gamma

    @override
    def derivative(self, state: torch.Tensor) -> torch.Tensor:
        susceptible, infected, _ = state.unbind(dim=-1)
        infections = self._beta * susceptible * infected
        recoveries = self._gamma * infected
        return torch.stack([-infections, infections - recoveries, recoveries], dim=-1)


class LotkaVolterra(DatasetModel):
    r"""Implement trajectories of the Lotka-Volterra predator-prey system.

    ``dx/dt = x (alpha - beta y)`` and ``dy/dt = y (delta x - gamma)``
    are integrated with the 4th order Runge-Kutta method. The initial
    number of preys and of predators is uniform in
    ``[0.5, 1.5)`` times ``prey`` and ``predator``. The key ``value`` has
    the shape ``(num_examples, length, 2)``: preys and predators, after
    ``1, ..., length`` steps.

    Args:
        alpha: The growth rate of the preys, greater than 0.
        beta: The rate of predation, greater than 0.
        delta: The growth rate of the predators for each prey, greater
            than 0.
        gamma: The death rate of the predators, greater than 0.
        prey: The typical initial number of preys, greater than 0.
        predator: The typical initial number of predators, greater
            than 0.
        dt: The time between two steps, greater than 0.
        noise_std: The standard deviation of the observation noise.

    Raises:
        TypeError: if a parameter is not a number.
        ValueError: if a parameter is not valid, or at sampling if the
            trajectories diverge.

    Example usage:

    ```pycon

    >>> from startorch.datasets.timeseries import LotkaVolterra
    >>> LotkaVolterra().sample(2, sizes={"time": 5}, rng=1)["value"].shape
    torch.Size([2, 5, 2])

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {ct.VALUE: "target"}

    def __init__(
        self,
        *,
        alpha: float = 1.1,
        beta: float = 0.4,
        delta: float = 0.1,
        gamma: float = 0.4,
        prey: float = 10.0,
        predator: float = 5.0,
        dt: float = 0.1,
        noise_std: float = 0.0,
    ) -> None:
        args = {
            "alpha": alpha,
            "beta": beta,
            "delta": delta,
            "gamma": gamma,
            "prey": prey,
            "predator": predator,
            "dt": dt,
        }
        for name, value in args.items():
            validate_finite(value, name=name)
            validate_gt(value, 0, name=name)
        super().__init__(
            **{name: float(value) for name, value in args.items()},
            noise_std=validate_noise_std(noise_std),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        step = LotkaVolterraStep(
            **{name: self._args[name] for name in ("alpha", "beta", "delta", "gamma", "dt")}
        )
        start = torch.tensor(
            [self._args["prey"], self._args["predator"]],
            dtype=torch.get_default_dtype(),
            device="cpu",
        )
        variables = {
            "start": Constant(start) * Uniform(0.5, 1.5, shape=(2,)),
            "state": Scan(init={"x": Ref("start")}, step={"x": step(prev("x"))}, output="x"),
            ct.VALUE: add_noise(Ref("state"), self._args["noise_std"], (2,)),
        }
        return variables, [ct.VALUE]


class SIR(DatasetModel):
    r"""Implement epidemics of the SIR model.

    ``dS/dt = -beta S I``, ``dI/dt = beta S I - gamma I`` and
    ``dR/dt = gamma I`` are integrated with the 4th order Runge-Kutta
    method. The values are fractions of the population. The initial
    fraction of infected is uniform in ``[min_infected, max_infected)``,
    the rest of the population is susceptible. The key ``value`` has the
    shape ``(num_examples, length, 3)``: susceptible, infected and
    recovered, after ``1, ..., length`` steps.

    Args:
        beta: The rate of infection, greater than 0.
        gamma: The rate of recovery, greater than 0.
        min_infected: The minimum initial fraction of infected, in
            ``[0, 1]``.
        max_infected: The maximum initial fraction of infected, in
            ``[min_infected, 1]``.
        dt: The time between two steps, greater than 0.
        noise_std: The standard deviation of the observation noise.

    Raises:
        TypeError: if a parameter is not a number.
        ValueError: if a parameter is not valid, or at sampling if the
            trajectories diverge.

    Example usage:

    ```pycon

    >>> from startorch.datasets.timeseries import SIR
    >>> SIR().sample(2, sizes={"time": 5}, rng=1)["value"].shape
    torch.Size([2, 5, 3])

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {ct.VALUE: "target"}

    def __init__(
        self,
        *,
        beta: float = 0.3,
        gamma: float = 0.1,
        min_infected: float = 0.001,
        max_infected: float = 0.01,
        dt: float = 1.0,
        noise_std: float = 0.0,
    ) -> None:
        for name, value in (("beta", beta), ("gamma", gamma), ("dt", dt)):
            validate_finite(value, name=name)
            validate_gt(value, 0, name=name)
        for name, value in (("min_infected", min_infected), ("max_infected", max_infected)):
            validate_finite(value, name=name)
            validate_range(value, 0.0, 1.0, name=name)
        validate_ge(max_infected, min_infected, name="max_infected")
        super().__init__(
            beta=float(beta),
            gamma=float(gamma),
            min_infected=float(min_infected),
            max_infected=float(max_infected),
            dt=float(dt),
            noise_std=validate_noise_std(noise_std),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        step = SIRStep(**{name: self._args[name] for name in ("beta", "gamma", "dt")})
        infected = Uniform(self._args["min_infected"], self._args["max_infected"], shape=(1,))
        variables = {
            "infected": infected,
            "start": Concat()(1.0 - Ref("infected"), "infected", Ref("infected") * 0.0),
            "state": Scan(init={"x": Ref("start")}, step={"x": step(prev("x"))}, output="x"),
            ct.VALUE: add_noise(Ref("state"), self._args["noise_std"], (3,)),
        }
        return variables, [ct.VALUE]
