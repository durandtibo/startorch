r"""Contain the generator of Ornstein-Uhlenbeck processes."""

from __future__ import annotations

__all__ = ["OrnsteinUhlenbeck"]

import math
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_ge, validate_gt

from startorch.core.field import Field
from startorch.core.generator import Generator

if TYPE_CHECKING:
    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class OrnsteinUhlenbeck(Generator):
    r"""Implement a sequence generator of Ornstein-Uhlenbeck processes,
    which revert to a mean.

    The process ``dx = theta * (mean - x) dt + sigma dW`` is sampled
    every ``dt`` with its exact discretization. It starts from its
    stationary distribution, a Normal distribution of standard
    deviation ``sigma / sqrt(2 * theta)``. The time steps are computed
    one by one in a Python loop.

    Args:
        mean: The long-term mean.
        theta: The speed of the reversion, greater than 0.
        sigma: The volatility, non-negative.
        dt: The time between two steps, greater than 0.

    Raises:
        TypeError: if a parameter is not a number.
        ValueError: if a parameter is not finite or not in its range.

    Example usage:

    ```pycon

    >>> from startorch.sequence import OrnsteinUhlenbeck
    >>> OrnsteinUhlenbeck().generate((2, 5))
    tensor([[...]])

    ```
    """

    spec = Field("float", (), time=True)

    min_ndim = 2

    def __init__(
        self, *, mean: float = 0.0, theta: float = 1.0, sigma: float = 1.0, dt: float = 0.1
    ) -> None:
        super().__init__()
        validate_finite(mean, name="mean")
        for name, value in (("theta", theta), ("dt", dt)):
            validate_finite(value, name=name)
            validate_gt(value, 0, name=name)
        validate_finite(sigma, name="sigma")
        validate_ge(sigma, 0, name="sigma")
        self._mean = float(mean)
        self._theta = float(theta)
        self._sigma = float(sigma)
        self._dt = float(dt)

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        noise = torch.randn(size, generator=stream.torch(device), device=device)
        decay = math.exp(-self._theta * self._dt)
        stationary = self._sigma / math.sqrt(2.0 * self._theta)
        step = stationary * math.sqrt(-math.expm1(-2.0 * self._theta * self._dt))
        values = torch.empty_like(noise)
        for t in range(size[1]):
            values[:, t] = (
                stationary * noise[:, t]
                if t == 0
                else decay * values[:, t - 1] + step * noise[:, t]
            )
        return values + self._mean
