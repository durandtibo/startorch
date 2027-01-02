r"""Contain the time steps of partial differential equations on a
periodic line.

The last dimension of a state is the space: ``size`` points regularly
spaced on a line of length ``length`` whose ends are joined.
"""

from __future__ import annotations

__all__ = ["BurgersStep", "HeatStep", "WaveStep"]

import math

import torch
from coola.validation import validate_finite, validate_ge, validate_gt
from typing_extensions import override

from startorch.core.op import Op
from startorch.core.var import Var
from startorch.processes.ode import ODEStep


class HeatStep(Op):
    r"""Implement a time step of the heat equation
    ``du/dt = diffusivity * d2u/dx2``, solved exactly for the Fourier
    modes of the state.

    The input and the output are states of shape ``(..., size)``.

    Args:
        diffusivity: The diffusivity, non-negative.
        dt: The time of a step, greater than 0.
        length: The length of the line, greater than 0.

    Raises:
        TypeError: if an argument is not a number.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.processes.pde import HeatStep
    >>> HeatStep(diffusivity=0.1, dt=1.0).apply(torch.ones(4))
    tensor([1., 1., 1., 1.])

    ```
    """

    min_event_ndim = 1

    def __init__(self, *, diffusivity: float, dt: float, length: float = 1.0) -> None:
        super().__init__()
        validate_finite(diffusivity, name="diffusivity")
        validate_ge(diffusivity, 0, name="diffusivity")
        _validate_grid(dt, length)
        self._diffusivity = float(diffusivity)
        self._dt = float(dt)
        self._length = float(length)

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (state,) = inputs
        size = state.shape[-1]
        wavenumber = _wavenumbers(size, self._length, state.device)
        decay = (-self._diffusivity * self._dt * wavenumber**2).exp()
        return torch.fft.irfft(torch.fft.rfft(state) * decay.to(state.dtype), n=size)

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("float", variables[0].shape)


class WaveStep(Op):
    r"""Implement a time step of the wave equation
    ``d2u/dt2 = speed ** 2 * d2u/dx2``, solved exactly for the Fourier
    modes of the state.

    The input and the output are states of shape ``(..., 2, size)``:
    the displacement ``u`` and its time derivative.

    Args:
        speed: The speed of the waves, non-negative.
        dt: The time of a step, greater than 0.
        length: The length of the line, greater than 0.

    Raises:
        TypeError: if an argument is not a number.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.processes.pde import WaveStep
    >>> state = torch.stack([torch.ones(4), torch.zeros(4)])
    >>> WaveStep(speed=1.0, dt=0.5).apply(state)
    tensor([[1., 1., 1., 1.],
            [0., 0., 0., 0.]])

    ```
    """

    min_event_ndim = 2

    def __init__(self, *, speed: float, dt: float, length: float = 1.0) -> None:
        super().__init__()
        validate_finite(speed, name="speed")
        validate_ge(speed, 0, name="speed")
        _validate_grid(dt, length)
        self._speed = float(speed)
        self._dt = float(dt)
        self._length = float(length)

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (state,) = inputs
        size = state.shape[-1]
        frequency = self._speed * _wavenumbers(size, self._length, state.device)
        angle = frequency * self._dt
        cos, sin = angle.cos().to(state.dtype), angle.sin().to(state.dtype)
        # sin(angle) / frequency, whose limit is dt for the constant mode
        ratio = (self._dt * torch.sinc(angle / math.pi)).to(state.dtype)
        displacement, velocity = torch.fft.rfft(state).unbind(dim=-2)
        new = torch.stack(
            [
                cos * displacement + ratio * velocity,
                -frequency.to(state.dtype) * sin * displacement + cos * velocity,
            ],
            dim=-2,
        )
        return torch.fft.irfft(new, n=size)

    @override
    def infer(self, *variables: Var) -> Var:
        shape = variables[0].shape
        if shape[-2] != 2:
            msg = f"The state of a wave has to have the shape (..., 2, size) (received {shape})"
            raise ValueError(msg)
        return Var("float", shape)


class BurgersStep(ODEStep):
    r"""Implement a time step of the viscous Burgers equation
    ``du/dt + u * du/dx = viscosity * d2u/dx2``, with central
    differences in space and the 4th order Runge-Kutta method.

    The input and the output are states of shape ``(..., size)``. The
    scheme is stable only if ``dt`` is small compared with
    ``dx ** 2 / viscosity`` and ``dx / max(abs(u))``, where
    ``dx = length / size``, and it oscillates around shocks that are
    thinner than ``dx``.

    Args:
        viscosity: The viscosity, non-negative.
        dt: The time of a step, greater than 0.
        length: The length of the line, greater than 0.

    Raises:
        TypeError: if an argument is not a number.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.processes.pde import BurgersStep
    >>> BurgersStep(viscosity=0.01, dt=0.01).apply(torch.ones(4))
    tensor([1., 1., 1., 1.])

    ```
    """

    def __init__(self, *, viscosity: float, dt: float, length: float = 1.0) -> None:
        validate_finite(viscosity, name="viscosity")
        validate_ge(viscosity, 0, name="viscosity")
        _validate_grid(dt, length)
        super().__init__(dt=float(dt))
        self._viscosity = float(viscosity)
        self._length = float(length)

    @override
    def derivative(self, state: torch.Tensor) -> torch.Tensor:
        dx = self._length / state.shape[-1]
        ahead, behind = state.roll(-1, dims=-1), state.roll(1, dims=-1)
        # the conservative form keeps the mean of the state
        advection = (ahead**2 - behind**2) / (4.0 * dx)
        diffusion = (ahead - 2.0 * state + behind) / dx**2
        return self._viscosity * diffusion - advection


def _validate_grid(dt: float, length: float) -> None:
    r"""Check the time step and the length of the line.

    Args:
        dt: The time of a step.
        length: The length of the line.

    Raises:
        TypeError: if a value is not a number.
        ValueError: if a value is not finite and greater than 0.
    """
    for name, value in (("dt", dt), ("length", length)):
        validate_finite(value, name=name)
        validate_gt(value, 0, name=name)


def _wavenumbers(size: int, length: float, device: torch.device) -> torch.Tensor:
    r"""Compute the wave numbers of the Fourier modes of a state.

    Args:
        size: The number of points.
        length: The length of the line.
        device: The device of the result.

    Returns:
        The wave numbers of the modes of ``torch.fft.rfft``.
    """
    return 2.0 * math.pi * torch.fft.rfftfreq(size, d=length / size, device=device)
