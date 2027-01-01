r"""Contain the diffusion processes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = ["OrnsteinUhlenbeck", "Wiener"]

import math

from coola.validation import validate_finite, validate_ge, validate_gt
from typing_extensions import override

from startorch.core.expr import Ref, unwrap
from startorch.laws import Normal
from startorch.processes.process import Process, Signal
from startorch.processes.scan import prev
from startorch.utils.validation import validate_size

if TYPE_CHECKING:
    import torch

    from startorch.core.keys import Keys


class OrnsteinUhlenbeck(Process):
    r"""Implement a stationary Ornstein-Uhlenbeck process sampled with a
    step ``dt``.

    Args:
        mean: The long term mean.
        theta: The speed of the return to the mean, greater than 0.
        sigma: The volatility, non-negative.
        dt: The time between two steps, greater than 0.
        shape: The event shape of the values of a step.

    Raises:
        TypeError: if an argument is not a number.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.processes import OrnsteinUhlenbeck
    >>> OrnsteinUhlenbeck().sample(4, sizes={"time": 10}, rng=1).shape
    torch.Size([4, 10])

    ```
    """

    def __init__(
        self,
        *,
        mean: float = 0.0,
        theta: float = 1.0,
        sigma: float = 1.0,
        dt: float = 0.1,
        shape: tuple[int, ...] = (),
    ) -> None:
        validate_finite(mean, name="mean")
        for name, value in (("theta", theta), ("dt", dt)):
            validate_finite(value, name=name)
            validate_gt(value, 0, name=name)
        validate_finite(sigma, name="sigma")
        validate_ge(sigma, 0, name="sigma")
        shape = validate_size(shape, name="shape")
        decay = math.exp(-theta * dt)
        stationary = sigma / math.sqrt(2.0 * theta)
        scale = stationary * math.sqrt(-math.expm1(-2.0 * theta * dt))
        noise = Normal(shape=shape)
        start = Normal(shape=shape)
        args = {"mean": mean, "theta": theta, "sigma": sigma, "dt": dt, "shape": shape}
        self._args = args
        super().__init__(
            init={"x": stationary * start},
            step={"x": decay * prev("x") + scale * noise, "value": float(mean) + Ref("x")},
            output="value",
        )

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return unwrap(self._args)


class Wiener(Signal):
    r"""Implement a Wiener process: the first value is 0 and the
    increments are Normal.

    Args:
        std: The standard deviation of an increment, non-negative.
        shape: The event shape of the values of a step.

    Raises:
        TypeError: if ``std`` is not a number.
        ValueError: if ``std`` is negative or not finite.

    Example usage:

    ```pycon

    >>> from startorch.processes import Wiener
    >>> Wiener(std=0.0).sample(1, sizes={"time": 3})
    tensor([[0., 0., 0.]])

    ```
    """

    def __init__(self, std: float = 1.0, *, shape: tuple[int, ...] = ()) -> None:
        super().__init__(shape=shape)
        validate_finite(std, name="std")
        validate_ge(std, 0, name="std")
        self._std = float(std)

    @override
    def generate(self, size: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        increments = keys.normal(size).mul(self._std)
        increments[:, :1] = 0
        return increments.cumsum(dim=1)
