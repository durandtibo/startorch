r"""Contain the processes of volatility."""

from __future__ import annotations

from typing import Any

__all__ = ["Garch"]

import math

from coola.validation import validate_finite, validate_ge, validate_gt
from typing_extensions import override

from startorch.core.expr import unwrap
from startorch.laws import Normal
from startorch.ops import Sqrt
from startorch.processes.process import Process
from startorch.processes.scan import prev
from startorch.utils.validation import validate_size


class Garch(Process):
    r"""Implement a GARCH(1,1) process:
    ``var[t] = omega + alpha * x[t-1] ** 2 + beta * var[t-1]`` and
    ``x[t] = sqrt(var[t]) * noise[t]``, with a standard Normal noise.

    Args:
        omega: The constant of the variance, greater than 0.
        alpha: The weight of the previous value, non-negative.
        beta: The weight of the previous variance, non-negative, with
            ``alpha + beta < 1``.
        shape: The event shape of the values of a step.
        warmup: The number of steps discarded before the first one.

    Raises:
        TypeError: if an argument is not a number.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.processes import Garch
    >>> Garch().sample(4, sizes={"time": 10}, rng=1).shape
    torch.Size([4, 10])

    ```
    """

    def __init__(
        self,
        *,
        omega: float = 0.1,
        alpha: float = 0.1,
        beta: float = 0.8,
        shape: tuple[int, ...] = (),
        warmup: int = 100,
    ) -> None:
        validate_finite(omega, name="omega")
        validate_gt(omega, 0, name="omega")
        for name, value in (("alpha", alpha), ("beta", beta)):
            validate_finite(value, name=name)
            validate_ge(value, 0, name=name)
        if alpha + beta >= 1:
            msg = f"`alpha` + `beta` has to be lower than 1 (received {alpha} + {beta})"
            raise ValueError(msg)
        shape = validate_size(shape, name="shape")
        start = omega / (1.0 - alpha - beta)
        args = {
            "omega": omega,
            "alpha": alpha,
            "beta": beta,
            "shape": shape,
            "warmup": warmup,
        }
        self._args = args
        super().__init__(
            init={"var": start, "value": Normal(std=math.sqrt(start), shape=shape)},
            step={
                "var": omega + alpha * prev("value") ** 2 + beta * prev("var"),
                "value": Sqrt()("var") * Normal(shape=shape),
            },
            output="value",
            warmup=warmup,
        )

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return unwrap(self._args)
