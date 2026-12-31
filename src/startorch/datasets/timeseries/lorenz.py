r"""Contain the trajectories of the Lorenz system."""

from __future__ import annotations

__all__ = ["Lorenz", "LorenzStep"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_ge, validate_gt, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.core.field import Field
from startorch.core.op import Op
from startorch.datasets.base import DatasetModel
from startorch.laws import Normal
from startorch.temporal import Scan, prev

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.stream import Stream


class LorenzStep(Op):
    r"""Implement a time step of the Lorenz system with the 4th order
    Runge-Kutta method.

    The input and the output are states of shape ``(..., 3)``.

    Args:
        sigma: The Prandtl number.
        rho: The Rayleigh number.
        beta: The geometric factor.
        dt: The time of a step.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.timeseries.lorenz import LorenzStep
    >>> LorenzStep(sigma=10.0, rho=28.0, beta=2.0, dt=0.01).apply(torch.zeros(1, 3))
    tensor([[0., 0., 0.]])

    ```
    """

    min_event_ndim = 1

    def __init__(self, *, sigma: float, rho: float, beta: float, dt: float) -> None:
        super().__init__()
        self._sigma = sigma
        self._rho = rho
        self._beta = beta
        self._dt = dt

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (state,) = inputs
        k1 = self._derivative(state)
        k2 = self._derivative(state + 0.5 * self._dt * k1)
        k3 = self._derivative(state + 0.5 * self._dt * k2)
        k4 = self._derivative(state + self._dt * k3)
        return state + self._dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def _derivative(self, state: torch.Tensor) -> torch.Tensor:
        r"""Compute the derivative of the Lorenz system.

        Args:
            state: The states, of shape ``(..., 3)``.

        Returns:
            The derivatives, of the same shape.
        """
        x, y, z = state.unbind(dim=-1)
        return torch.stack(
            [self._sigma * (y - x), x * (self._rho - z) - y, x * y - self._beta * z], dim=-1
        )

    @override
    def _infer(self, *fields: Field) -> Field:
        return Field("float", fields[0].shape)


class Lorenz(DatasetModel):
    r"""Implement trajectories of the chaotic Lorenz system.

    ``dx/dt = sigma (y - x)``, ``dy/dt = x (rho - z) - y`` and
    ``dz/dt = x y - beta z`` are integrated with the 4th order
    Runge-Kutta method. Each trajectory starts near ``(0, 1, 1)``, with a
    standard Normal noise, and the first ``warmup`` steps are discarded.
    The key ``value`` has the shape ``(num_examples, length, 3)``. The
    time steps are computed one by one in a Python loop.

    Args:
        sigma: The Prandtl number.
        rho: The Rayleigh number.
        beta: The geometric factor.
        dt: The time between two steps, greater than 0. The integration
            is inaccurate if it is large.
        warmup: The number of steps computed and discarded before the
            output.

    Raises:
        TypeError: if a parameter has not the right type.
        ValueError: if a parameter is not finite, ``dt`` is not greater
            than 0 or ``warmup`` is negative, or at sampling if the
            trajectories diverge.

    Example usage:

    ```pycon

    >>> from startorch.datasets.timeseries import Lorenz
    >>> Lorenz().sample(2, length=5, rng=1)
    {'value': tensor([[[...]]])}

    ```
    """

    def __init__(
        self,
        *,
        sigma: float = 10.0,
        rho: float = 28.0,
        beta: float = 8.0 / 3.0,
        dt: float = 0.01,
        warmup: int = 500,
    ) -> None:
        for name, value in (("sigma", sigma), ("rho", rho), ("beta", beta), ("dt", dt)):
            validate_finite(value, name=name)
        validate_gt(dt, 0, name="dt")
        validate_int(warmup, name="warmup")
        validate_ge(warmup, 0, name="warmup")
        super().__init__(
            sigma=float(sigma),
            rho=float(rho),
            beta=float(beta),
            dt=float(dt),
            warmup=int(warmup),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        step = LorenzStep(**{name: self._args[name] for name in ("sigma", "rho", "beta", "dt")})
        variables = {
            ct.VALUE: Scan(
                init={"state": Normal(mean=[0.0, 1.0, 1.0])},
                step={"state": step(prev("state"))},
                output="state",
                warmup=self._args["warmup"],
            )
        }
        return variables, [ct.VALUE]
