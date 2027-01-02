r"""Contain the processes of volatility."""

from __future__ import annotations

from typing import Any

__all__ = ["Garch", "Heston"]

import math

from coola.validation import validate_finite, validate_ge, validate_gt, validate_range
from typing_extensions import override

from startorch.core.expr import Ref, unwrap
from startorch.laws import Normal
from startorch.ops import Clamp, Exp, Sqrt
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


class Heston(Process):
    r"""Implement the stochastic volatility model of Heston of a price:
    ``dS = drift * S * dt + sqrt(v) * S * dW1`` and
    ``dv = theta * (mean - v) * dt + xi * sqrt(v) * dW2``, where the two
    Brownian motions have a correlation ``rho``.

    It is solved with the Euler scheme with full truncation on the
    logarithm of the price. The variance starts at ``mean``. The values
    are the prices after ``1, ..., length`` steps.

    Args:
        drift: The expected return by unit of time.
        mean: The long term mean of the variance, greater than 0.
        theta: The speed of the return of the variance to its mean,
            greater than 0.
        xi: The volatility of the variance, non-negative.
        rho: The correlation of the two noises, in ``[-1, 1]``.
        init: The price before the first step, greater than 0.
        dt: The time between two steps, greater than 0.
        shape: The event shape of the values of a step.
        warmup: The number of steps discarded before the first one.

    Raises:
        TypeError: if an argument is not a number.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.processes import Heston
    >>> Heston().sample(4, sizes={"time": 10}, rng=1).shape
    torch.Size([4, 10])

    ```
    """

    def __init__(
        self,
        *,
        drift: float = 0.0,
        mean: float = 0.04,
        theta: float = 2.0,
        xi: float = 0.3,
        rho: float = -0.7,
        init: float = 1.0,
        dt: float = 0.01,
        shape: tuple[int, ...] = (),
        warmup: int = 0,
    ) -> None:
        for name, value in (("drift", drift),):
            validate_finite(value, name=name)
        for name, value in (
            ("mean", mean),
            ("theta", theta),
            ("init", init),
            ("dt", dt),
        ):
            validate_finite(value, name=name)
            validate_gt(value, 0, name=name)
        for name, value in (("xi", xi),):
            validate_finite(value, name=name)
            validate_ge(value, 0, name=name)
        validate_finite(rho, name="rho")
        validate_range(rho, name="rho", low=-1.0, high=1.0)
        shape = validate_size(shape, name="shape")
        self._args = {
            "drift": drift,
            "mean": mean,
            "theta": theta,
            "xi": xi,
            "rho": rho,
            "init": init,
            "dt": dt,
            "shape": shape,
            "warmup": warmup,
        }
        variance = Clamp(min_value=0.0)(prev("var"))
        volatility = Sqrt()(variance) * math.sqrt(dt)
        super().__init__(
            init={"var": float(mean), "log_price": math.log(init)},
            step={
                "first": Normal(shape=shape),
                "second": Normal(shape=shape),
                "var": prev("var")
                + float(theta) * float(dt) * (float(mean) - variance)
                + float(xi)
                * volatility
                * (float(rho) * Ref("first") + math.sqrt(1.0 - rho**2) * Ref("second")),
                "log_price": prev("log_price")
                + float(drift) * float(dt)
                - 0.5 * float(dt) * variance
                + volatility * Ref("first"),
                "price": Exp()("log_price"),
            },
            output="price",
            warmup=warmup,
        )

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return unwrap(self._args)
