r"""Contain the stochastic differential equations."""

from __future__ import annotations

__all__ = ["SDE"]

import math
from typing import TYPE_CHECKING, Any

from coola.validation import validate_finite, validate_gt
from typing_extensions import override

from startorch.core.expr import as_expr, unwrap
from startorch.laws import Normal
from startorch.processes.process import Process
from startorch.processes.scan import prev
from startorch.utils.validation import validate_size

if TYPE_CHECKING:
    import torch

    from startorch.core.expr import Expr

    Parameter = Expr | str | float | torch.Tensor | list | dict


class SDE(Process):
    r"""Implement a stochastic differential equation
    ``dx = drift * dt + diffusion * dW``, solved with the Euler-Maruyama
    scheme:
    ``x[t] = x[t-1] + drift * dt + diffusion * sqrt(dt) * noise[t]``,
    with a standard Normal noise.

    ``drift`` and ``diffusion`` are expressions that read the previous
    value with ``prev("x")``, so they give the equation, for example
    ``theta * (mu - prev("x"))``. The values are the ones after
    ``1, ..., length`` steps: ``init`` is not one of them.

    The scheme has a bias that grows with ``dt``.

    Args:
        drift: The drift.
        diffusion: The diffusion.
        init: The value before the first step.
        dt: The time between two steps, greater than 0.
        shape: The shape of the noise of a step, one independent noise
            for each element.
        warmup: The number of steps discarded before the first one.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid, or at sampling if the
            values diverge.

    Example usage:

    ```pycon

    >>> from startorch.processes import SDE, prev
    >>> process = SDE(drift=-prev("x"), diffusion=0.5, init=1.0, dt=0.1)
    >>> process.sample(4, sizes={"time": 10}, rng=1).shape
    torch.Size([4, 10])

    ```
    """

    def __init__(
        self,
        drift: Parameter = 0.0,
        diffusion: Parameter = 1.0,
        *,
        init: Parameter = 0.0,
        dt: float = 0.01,
        shape: tuple[int, ...] = (),
        warmup: int = 0,
    ) -> None:
        validate_finite(dt, name="dt")
        validate_gt(dt, 0, name="dt")
        shape = validate_size(shape, name="shape")
        drift, diffusion, init = as_expr(drift), as_expr(diffusion), as_expr(init)
        self._args = {
            "drift": drift,
            "diffusion": diffusion,
            "init": init,
            "dt": float(dt),
            "shape": shape,
            "warmup": warmup,
        }
        noise = Normal(std=math.sqrt(dt), shape=shape)
        super().__init__(
            init={"x": init},
            step={"x": prev("x") + drift * float(dt) + diffusion * noise},
            output="x",
            warmup=warmup,
        )

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return unwrap(self._args)
