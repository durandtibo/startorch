r"""Contain the example generator of the Lorenz system."""

from __future__ import annotations

__all__ = ["Lorenz"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_finite, validate_ge, validate_gt, validate_int

from startorch import constants as ct
from startorch.example.base import ExampleGenerator
from startorch.utils.device import get_device

if TYPE_CHECKING:
    from startorch.utils.typing import Size


class Lorenz(ExampleGenerator):
    r"""Implement an example generator of trajectories of the chaotic
    Lorenz system.

    ``dx/dt = sigma (y - x)``, ``dy/dt = x (rho - z) - y`` and
    ``dz/dt = x y - beta z`` are integrated with the 4th order
    Runge-Kutta method. Each trajectory starts near ``(0, 1, 1)``, with a
    standard Normal noise, and the first ``warmup`` steps are discarded.
    The key ``value`` has the shape ``(batch_size, seq_len, 3)``. ``size``
    is ``(batch_size, seq_len)``. The time steps are computed one by one
    in a Python loop.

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
            than 0 or ``warmup`` is negative, or at generation if
            ``size`` does not have 2 dimensions.

    Example usage:

    ```pycon

    >>> from startorch.example import Lorenz
    >>> Lorenz().generate((2, 5))
    {'value': tensor([[[...]]])}

    ```
    """

    _min_ndim: ClassVar[int] = 2

    def __init__(
        self,
        *,
        sigma: float = 10.0,
        rho: float = 28.0,
        beta: float = 8.0 / 3.0,
        dt: float = 0.01,
        warmup: int = 500,
    ) -> None:
        super().__init__()
        for name, value in (("sigma", sigma), ("rho", rho), ("beta", beta), ("dt", dt)):
            validate_finite(value, name=name)
        validate_gt(dt, 0, name="dt")
        validate_int(warmup, name="warmup")
        validate_ge(warmup, 0, name="warmup")
        self._sigma = float(sigma)
        self._rho = float(rho)
        self._beta = float(beta)
        self._dt = float(dt)
        self._warmup = int(warmup)

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> dict[str, torch.Tensor]:
        if len(size) != 2:
            msg = f"`size` has to be (batch_size, seq_len) (received {tuple(size)})"
            raise ValueError(msg)
        batch_size, seq_len = size
        state = torch.randn(batch_size, 3, generator=rng, device=get_device(rng))
        state = state + state.new_tensor([0.0, 1.0, 1.0])
        values = state.new_empty(batch_size, seq_len, 3)
        for t in range(self._warmup + seq_len):
            if t:
                state = self._step(state)
            if t >= self._warmup:
                values[:, t - self._warmup] = state
        return {ct.VALUE: values}

    def _step(self, state: torch.Tensor) -> torch.Tensor:
        r"""Compute the state after a time step with the 4th order
        Runge-Kutta method.

        Args:
            state: The states, of shape ``(batch_size, 3)``.

        Returns:
            The new states.
        """
        k1 = self._derivative(state)
        k2 = self._derivative(state + 0.5 * self._dt * k1)
        k3 = self._derivative(state + 0.5 * self._dt * k2)
        k4 = self._derivative(state + self._dt * k3)
        return state + self._dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def _derivative(self, state: torch.Tensor) -> torch.Tensor:
        r"""Compute the derivative of the Lorenz system.

        Args:
            state: The states, of shape ``(batch_size, 3)``.

        Returns:
            The derivatives, of the same shape.
        """
        x, y, z = state.unbind(dim=1)
        return torch.stack(
            [self._sigma * (y - x), x * (self._rho - z) - y, x * y - self._beta * z], dim=1
        )
