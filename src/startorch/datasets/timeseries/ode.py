r"""Contain the time step of an ordinary differential equation."""

from __future__ import annotations

__all__ = ["ODEStep"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from typing_extensions import override

from startorch.core.op import Op
from startorch.core.var import Var

if TYPE_CHECKING:
    import torch

    from startorch.core.stream import Stream


class ODEStep(Op, ABC):
    r"""Define the base class of the time step of an ordinary differential
    equation ``dx/dt = f(x)`` with the 4th order Runge-Kutta method.

    The input and the output are states of shape ``(..., state_size)``.
    A child class implements ``derivative``, the function ``f``.

    Args:
        dt: The time of a step.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.timeseries.ode import ODEStep
    >>> class Growth(ODEStep):
    ...     def derivative(self, state):
    ...         return state
    ...
    >>> Growth(dt=0.1).apply(torch.ones(1))
    tensor([1.1052])

    ```
    """

    min_event_ndim = 1

    def __init__(self, *, dt: float) -> None:
        super().__init__()
        self._dt = dt

    @abstractmethod
    def derivative(self, state: torch.Tensor) -> torch.Tensor:
        r"""Compute the derivative of the states.

        Args:
            state: The states, of shape ``(..., state_size)``.

        Returns:
            The derivatives, of the same shape.
        """

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (state,) = inputs
        k1 = self.derivative(state)
        k2 = self.derivative(state + 0.5 * self._dt * k1)
        k3 = self.derivative(state + 0.5 * self._dt * k2)
        k4 = self.derivative(state + self._dt * k3)
        return state + self._dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("float", variables[0].shape)
