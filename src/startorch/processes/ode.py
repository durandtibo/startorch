r"""Contain the time step of an ordinary differential equation."""

from __future__ import annotations

__all__ = ["ODE", "ODEStep"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import torch
from coola.validation import validate_finite, validate_gt, validate_isinstance
from typing_extensions import override

from startorch.core.expr import as_expr, unwrap
from startorch.core.op import Op
from startorch.core.var import Var
from startorch.processes.process import Process
from startorch.processes.scan import prev

if TYPE_CHECKING:
    from startorch.core.expr import Expr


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
    >>> from startorch.processes.ode import ODEStep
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
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (state,) = inputs
        if not state.is_floating_point():
            state = state.to(torch.get_default_dtype())
        # each sum is one operation, as a step is computed many times
        k1 = self.derivative(state)
        k2 = self.derivative(torch.add(state, k1, alpha=0.5 * self._dt))
        k3 = self.derivative(torch.add(state, k2, alpha=0.5 * self._dt))
        k4 = self.derivative(torch.add(state, k3, alpha=self._dt))
        total = torch.add(k1, k2, alpha=2.0).add_(k3, alpha=2.0).add_(k4)
        return torch.add(state, total, alpha=self._dt / 6.0)

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("float", variables[0].shape)


class ODE(Process):
    r"""Implement the solution of an ordinary differential equation
    ``dx/dt = f(x)`` with the 4th order Runge-Kutta method.

    The values are the states after ``1, ..., length`` steps.

    Args:
        derivative: The operation that computes ``f`` from the states,
            of shape ``(..., state_size)``.
        init: The state before the first step, a vector.
        dt: The time between two steps, greater than 0.
        warmup: The number of steps discarded before the first one.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid, or at sampling if the
            values diverge.

    Example usage:

    ```pycon

    >>> from startorch.ops import Neg
    >>> from startorch.processes import ODE
    >>> ODE(Neg(), [1.0, 2.0], dt=0.1).sample(4, sizes={"time": 10}).shape
    torch.Size([4, 10, 2])

    ```
    """

    def __init__(
        self,
        derivative: Op,
        init: Expr | str | list | torch.Tensor | dict,
        *,
        dt: float = 0.01,
        warmup: int = 0,
    ) -> None:
        validate_isinstance(derivative, Op, name="derivative")
        validate_finite(dt, name="dt")
        validate_gt(dt, 0, name="dt")
        init = as_expr(init)
        self._args = {"derivative": derivative, "init": init, "dt": float(dt), "warmup": warmup}
        super().__init__(
            init={"x": init},
            step={"x": _OpStep(derivative, dt=float(dt))(prev("x"))},
            output="x",
            warmup=warmup,
        )

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return unwrap(self._args)


class _OpStep(ODEStep):
    r"""Implement the time step of an equation whose derivative is an
    operation.

    Args:
        operation: The operation that computes the derivative.
        dt: The time of a step.
    """

    def __init__(self, operation: Op, *, dt: float) -> None:
        super().__init__(dt=dt)
        self._operation = operation

    @override
    def derivative(self, state: torch.Tensor) -> torch.Tensor:
        return self._operation.apply(state)
