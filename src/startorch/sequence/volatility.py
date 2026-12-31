r"""Contain the generator of GARCH processes."""

from __future__ import annotations

__all__ = ["Garch"]

import math
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_ge, validate_gt, validate_int

from startorch.core.field import Field
from startorch.core.generator import Generator

if TYPE_CHECKING:
    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class Garch(Generator):
    r"""Implement a sequence generator of GARCH(1, 1) processes, whose
    volatility changes over time.

    ``x[t] = sqrt(v[t]) * z[t]`` with a standard Normal ``z`` and the
    variance ``v[t] = omega + alpha * x[t-1] ** 2 + beta * v[t-1]``. The
    variance starts at its long-term mean
    ``omega / (1 - alpha - beta)``, and the first ``warmup`` steps are
    computed and discarded. The time steps are computed one by one in a
    Python loop.

    Args:
        omega: The constant term of the variance, greater than 0.
        alpha: The weight of the previous squared value, non-negative.
        beta: The weight of the previous variance, non-negative.
            ``alpha + beta`` has to be lower than 1.
        warmup: The number of steps computed and discarded before the
            output.

    Raises:
        TypeError: if a parameter has not the right type.
        ValueError: if a parameter is not in its range.

    Example usage:

    ```pycon

    >>> from startorch.sequence import Garch
    >>> Garch().generate((2, 5))
    tensor([[...]])

    ```
    """

    spec = Field("float", (), time=True)

    min_ndim = 2

    def __init__(
        self, *, omega: float = 0.1, alpha: float = 0.1, beta: float = 0.8, warmup: int = 100
    ) -> None:
        super().__init__()
        validate_finite(omega, name="omega")
        validate_gt(omega, 0, name="omega")
        for name, value in (("alpha", alpha), ("beta", beta)):
            validate_finite(value, name=name)
            validate_ge(value, 0, name=name)
        if alpha + beta >= 1:
            msg = f"`alpha` + `beta` has to be lower than 1 (received {alpha} + {beta})"
            raise ValueError(msg)
        validate_int(warmup, name="warmup")
        validate_ge(warmup, 0, name="warmup")
        self._omega = float(omega)
        self._alpha = float(alpha)
        self._beta = float(beta)
        self._warmup = int(warmup)

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        total = self._warmup + size[1]
        noise = torch.randn(
            (size[0], total, *size[2:]), generator=stream.torch(device), device=device
        )
        values = torch.empty_like(noise)
        start = self._omega / (1.0 - self._alpha - self._beta)
        variance = torch.full_like(noise[:, :1], start).squeeze(1)
        value = noise[:, :1].squeeze(1) * math.sqrt(start) if total else variance
        for t in range(total):
            if t:
                variance = self._omega + self._alpha * value.square() + self._beta * variance
                value = variance.sqrt() * noise[:, t]
            values[:, t] = value
        return values[:, self._warmup :]
