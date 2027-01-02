r"""Contain the trajectories of the Lorenz system."""

from __future__ import annotations

__all__ = ["LorenzStep", "lorenz"]


from typing import TYPE_CHECKING

from coola.validation import validate_finite, validate_ge, validate_gt, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.laws import Normal
from startorch.processes import Scan, prev
from startorch.processes.ode import ODEStep

if TYPE_CHECKING:
    import torch


class LorenzStep(ODEStep):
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
        super().__init__(dt=dt)
        self._sigma = sigma
        self._rho = rho
        self._beta = beta

    @override
    def derivative(self, state: torch.Tensor) -> torch.Tensor:
        r"""Compute the derivative of the Lorenz system.

        Args:
            state: The states, of shape ``(..., 3)``.

        Returns:
            The derivatives, of the same shape.
        """
        # the linear terms as one product, then the two other terms
        linear = state.new_tensor(
            [[-self._sigma, self._rho, 0.0], [self._sigma, -1.0, 0.0], [0.0, 0.0, -self._beta]]
        )
        derivative = state @ linear
        x = state[..., 0]
        derivative[..., 1].addcmul_(x, state[..., 2], value=-1.0)
        derivative[..., 2].addcmul_(x, state[..., 1])
        return derivative


@recipe(
    difficulty=("rho",),
    budget_ms=150.0,
    defaults={"time": 100},
    no_density={"value": "a latent initial state"},
)
def lorenz(
    *,
    sigma: float = 10.0,
    rho: float = 28.0,
    beta: float = 8.0 / 3.0,
    dt: float = 0.01,
    warmup: int = 500,
) -> Model:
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

    >>> from startorch.datasets.timeseries import lorenz
    >>> lorenz().sample(2, sizes={"time": 5}, rng=1)
    {'value': tensor([[[...]]])}

    ```
    """
    for name, value in (("sigma", sigma), ("rho", rho), ("beta", beta), ("dt", dt)):
        validate_finite(value, name=name)
    validate_gt(dt, 0, name="dt")
    validate_int(warmup, name="warmup")
    validate_ge(warmup, 0, name="warmup")
    sigma = float(sigma)
    rho = float(rho)
    beta = float(beta)
    dt = float(dt)
    warmup = int(warmup)
    step = LorenzStep(sigma=sigma, rho=rho, beta=beta, dt=dt)
    variables = {
        ct.VALUE: Scan(
            init={"state": Normal(mean=[0.0, 1.0, 1.0])},
            step={"state": step(prev("state"))},
            output="state",
            warmup=warmup,
        )
    }
    return Model(variables, outputs=[ct.VALUE], roles={"value": "target"})
