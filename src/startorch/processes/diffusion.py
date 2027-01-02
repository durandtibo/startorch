r"""Contain the diffusion processes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    "CoxIngersollRoss",
    "FractionalBrownianMotion",
    "MertonJumpDiffusion",
    "OrnsteinUhlenbeck",
    "Wiener",
]

import math

import torch
from coola.validation import validate_finite, validate_ge, validate_gt, validate_lt
from typing_extensions import override

from startorch.core.expr import Ref, unwrap
from startorch.laws import Normal, Poisson
from startorch.ops import Clamp, Exp, Sqrt
from startorch.processes.process import Process, Signal
from startorch.processes.scan import prev
from startorch.utils.mask import apply_masks
from startorch.utils.validation import validate_size

if TYPE_CHECKING:
    from startorch.core.density import DensityInputs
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
        # the constants of the density
        self._law = (float(mean), decay, stationary, scale)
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

    @override
    def log_density(self, value: torch.Tensor, inputs: DensityInputs) -> torch.Tensor:
        # the first step has the stationary law, which the generic density of a
        # recurrence cannot find: it would have to integrate the value before it
        mean, decay, stationary, scale = self._law
        if scale == 0:
            msg = f"{inputs.name!r} has no density: it has no noise"
            raise NotImplementedError(msg)
        centered = value - mean
        loc = decay * torch.cat([torch.zeros_like(centered[:, :1]), centered[:, :-1]], dim=1)
        std = torch.full_like(centered, scale)
        std[:, :1] = stationary
        density = torch.distributions.Normal(loc, std, validate_args=False).log_prob(centered)
        return _sum_steps(density, inputs)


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
    def log_density(self, value: torch.Tensor, inputs: DensityInputs) -> torch.Tensor:
        # the increments are independent, and the first value is 0
        if self._std == 0:
            msg = f"{inputs.name!r} has no density: it has no noise"
            raise NotImplementedError(msg)
        increments = value.diff(dim=1, prepend=torch.zeros_like(value[:, :1]))
        law = torch.distributions.Normal(0.0, self._std, validate_args=False)
        density = law.log_prob(increments)
        density[:, :1] = torch.where(value[:, :1] == 0, 0.0, -torch.inf)
        return _sum_steps(density, inputs)

    @override
    def generate(self, size: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        increments = keys.normal(size).mul(self._std)
        increments[:, :1] = 0
        return increments.cumsum(dim=1)


class FractionalBrownianMotion(Signal):
    r"""Implement a fractional Brownian motion: a Gaussian process with
    stationary increments whose variance after ``t`` steps is
    ``std ** 2 * t ** (2 * hurst)``. The first value is 0.

    The sampling is exact, with the Cholesky factor of the covariance of
    the increments, whose time is cubic in the number of steps.

    Args:
        hurst: The Hurst exponent, in ``(0, 1)``. 0.5 gives a Wiener
            process, a lower value rougher series and a higher value
            smoother series.
        std: The standard deviation of an increment, greater than 0.
        shape: The event shape of the values of a step.

    Raises:
        TypeError: if an argument is not a number.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.processes import FractionalBrownianMotion
    >>> FractionalBrownianMotion(0.7).sample(4, sizes={"time": 10}, rng=1).shape
    torch.Size([4, 10])

    ```
    """

    def __init__(
        self, hurst: float = 0.5, *, std: float = 1.0, shape: tuple[int, ...] = ()
    ) -> None:
        super().__init__(shape=shape)
        validate_finite(hurst, name="hurst")
        validate_gt(hurst, 0, name="hurst")
        validate_lt(hurst, 1, name="hurst")
        validate_finite(std, name="std")
        validate_gt(std, 0, name="std")
        self._hurst = float(hurst)
        self._std = float(std)

    @override
    def log_density(self, value: torch.Tensor, inputs: DensityInputs) -> torch.Tensor:
        # the whitened increments give the density of each step given the earlier ones
        increments = value.diff(dim=1)
        num_examples, length, *event = increments.shape
        factor = _increment_factor(length, self._hurst) * self._std
        flat = increments.movedim(1, 0).reshape(length, num_examples * math.prod(event))
        white = torch.linalg.solve_triangular(factor, flat.cpu().double(), upper=False)
        scale = factor.diagonal().log().unsqueeze(1)
        density = -0.5 * white.square() - scale - 0.5 * math.log(2.0 * math.pi)
        density = density.reshape(length, num_examples, *event).movedim(0, 1).to(value)
        start = torch.where(value[:, :1] == 0, 0.0, -torch.inf)
        return _sum_steps(torch.cat([start, density], dim=1), inputs)

    @override
    def generate(self, size: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        noise = keys.normal(size)
        num_examples, length, *event = size
        if length == 0:
            return noise
        factor = _increment_factor(length - 1, self._hurst).to(noise) * self._std
        flat = noise[:, 1:].movedim(1, 0).reshape(length - 1, num_examples * math.prod(event))
        increments = (factor @ flat).reshape(length - 1, num_examples, *event).movedim(0, 1)
        start = torch.zeros_like(noise[:, :1])
        return torch.cat([start, increments.cumsum(dim=1)], dim=1)


class CoxIngersollRoss(Process):
    r"""Implement the process of Cox, Ingersoll and Ross,
    ``dx = theta * (mean - x) * dt + sigma * sqrt(x) * dW``.

    It is solved with the Euler scheme with full truncation: the drift
    and the diffusion read ``max(x, 0)``, which is also the value of a
    step. The process starts at ``mean``, and the values are the ones
    after ``1, ..., length`` steps. The scheme has a bias that grows
    with ``dt``.

    Args:
        mean: The long term mean, greater than 0.
        theta: The speed of the return to the mean, greater than 0.
        sigma: The volatility, non-negative.
        dt: The time between two steps, greater than 0.
        shape: The event shape of the values of a step.
        warmup: The number of steps discarded before the first one.

    Raises:
        TypeError: if an argument is not a number.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.processes import CoxIngersollRoss
    >>> CoxIngersollRoss().sample(4, sizes={"time": 10}, rng=1).shape
    torch.Size([4, 10])

    ```
    """

    def __init__(
        self,
        *,
        mean: float = 1.0,
        theta: float = 1.0,
        sigma: float = 0.5,
        dt: float = 0.01,
        shape: tuple[int, ...] = (),
        warmup: int = 0,
    ) -> None:
        for name, value in (
            ("mean", mean),
            ("theta", theta),
            ("dt", dt),
        ):
            validate_finite(value, name=name)
            validate_gt(value, 0, name=name)
        for name, value in (("sigma", sigma),):
            validate_finite(value, name=name)
            validate_ge(value, 0, name=name)
        shape = validate_size(shape, name="shape")
        self._args = {
            "mean": mean,
            "theta": theta,
            "sigma": sigma,
            "dt": dt,
            "shape": shape,
            "warmup": warmup,
        }
        positive = Clamp(min_value=0.0)(prev("x"))
        super().__init__(
            init={"x": float(mean)},
            step={
                "x": prev("x")
                + float(theta) * float(dt) * (float(mean) - positive)
                + float(sigma) * math.sqrt(dt) * Sqrt()(positive) * Normal(shape=shape),
                "value": Clamp(min_value=0.0)("x"),
            },
            output="value",
            warmup=warmup,
        )

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return unwrap(self._args)


class MertonJumpDiffusion(Process):
    r"""Implement the jump diffusion of Merton of a price: a geometric
    Brownian motion with jumps that arrive as a Poisson process, whose
    logarithms follow a Normal law.

    The drift is compensated, so the expected price after a time ``t``
    is ``init * exp(drift * t)``. The scheme is exact. The values are
    the prices after ``1, ..., length`` steps.

    Args:
        drift: The expected return by unit of time.
        sigma: The volatility, non-negative.
        jump_rate: The expected number of jumps by unit of time, greater
            than 0.
        jump_mean: The mean of the logarithm of a jump.
        jump_std: The standard deviation of the logarithm of a jump,
            non-negative.
        init: The price before the first step, greater than 0.
        dt: The time between two steps, greater than 0.
        shape: The event shape of the values of a step.
        warmup: The number of steps discarded before the first one.

    Raises:
        TypeError: if an argument is not a number.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.processes import MertonJumpDiffusion
    >>> MertonJumpDiffusion().sample(4, sizes={"time": 10}, rng=1).shape
    torch.Size([4, 10])

    ```
    """

    def __init__(
        self,
        *,
        drift: float = 0.0,
        sigma: float = 0.2,
        jump_rate: float = 1.0,
        jump_mean: float = 0.0,
        jump_std: float = 0.1,
        init: float = 1.0,
        dt: float = 0.01,
        shape: tuple[int, ...] = (),
        warmup: int = 0,
    ) -> None:
        for name, value in (
            ("drift", drift),
            ("jump_mean", jump_mean),
        ):
            validate_finite(value, name=name)
        for name, value in (
            ("sigma", sigma),
            ("jump_std", jump_std),
        ):
            validate_finite(value, name=name)
            validate_ge(value, 0, name=name)
        for name, value in (
            ("jump_rate", jump_rate),
            ("init", init),
            ("dt", dt),
        ):
            validate_finite(value, name=name)
            validate_gt(value, 0, name=name)
        shape = validate_size(shape, name="shape")
        self._args = {
            "drift": drift,
            "sigma": sigma,
            "jump_rate": jump_rate,
            "jump_mean": jump_mean,
            "jump_std": jump_std,
            "init": init,
            "dt": dt,
            "shape": shape,
            "warmup": warmup,
        }
        # the expected relative size of a jump
        jump = math.expm1(jump_mean + 0.5 * jump_std**2)
        trend = (drift - 0.5 * sigma**2 - jump_rate * jump) * dt
        count = Ref("count")
        super().__init__(
            init={"log_price": math.log(init)},
            step={
                "count": Poisson(float(jump_rate) * float(dt), shape=shape),
                # the sum of `count` Normal jumps is Normal
                "log_price": prev("log_price")
                + trend
                + float(sigma) * math.sqrt(dt) * Normal(shape=shape)
                + count * float(jump_mean)
                + Sqrt()(count) * float(jump_std) * Normal(shape=shape),
                "price": Exp()("log_price"),
            },
            output="price",
            warmup=warmup,
        )

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return unwrap(self._args)


def _increment_factor(length: int, hurst: float) -> torch.Tensor:
    r"""Compute the Cholesky factor of the covariance of the increments
    of a fractional Brownian motion of standard deviation 1.

    Args:
        length: The number of increments.
        hurst: The Hurst exponent, in ``(0, 1)``.

    Returns:
        The lower triangular factor, on the CPU in ``float64``.
    """
    lags = torch.arange(length, dtype=torch.float64, device="cpu")
    power = 2.0 * hurst
    autocovariance = 0.5 * ((lags + 1) ** power - 2 * lags**power + (lags - 1).abs() ** power)
    steps = torch.arange(length, device="cpu")
    return torch.linalg.cholesky(autocovariance[(steps.unsqueeze(1) - steps).abs()])


def _sum_steps(density: torch.Tensor, inputs: DensityInputs) -> torch.Tensor:
    r"""Sum the log densities of the steps of each example.

    Args:
        density: The log densities, of shape
            ``(num_examples, length, *event)``.
        inputs: The values and densities of the inputs, which give the
            padding mask.

    Returns:
        The sum over the event dimensions and the real steps, of shape
            ``(num_examples,)``.
    """
    density = apply_masks(density, ("time",), inputs.context.masks)
    return density.reshape(len(density), math.prod(density.shape[1:])).sum(dim=1)
