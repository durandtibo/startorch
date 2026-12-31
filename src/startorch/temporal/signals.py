r"""Contain the time series that are not a recurrence."""

from __future__ import annotations

__all__ = ["Arange", "ColoredNoise", "Constant"]

import math
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_finite
from typing_extensions import override

from startorch.core.expr import Expr, as_expr
from startorch.temporal.process import Signal

if TYPE_CHECKING:
    from collections.abc import Mapping

    from startorch.core.expr import Context
    from startorch.core.stream import Stream
    from startorch.core.var import Kind, Var


class Arange(Signal):
    r"""Implement the time series ``0, 1, 2, ...``.

    Args:
        shape: The event shape of the values of a step.

    Example usage:

    ```pycon

    >>> from startorch.temporal import Arange
    >>> Arange().sample(1, length=4)
    tensor([[0, 1, 2, 3]])

    ```
    """

    kind: ClassVar[Kind] = "int"

    @override
    def generate(
        self, size: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        steps = torch.arange(size[1], device=device)
        return steps.view(1, size[1], *[1] * (len(size) - 2)).expand(size).clone()


class ColoredNoise(Signal):
    r"""Implement a Gaussian noise whose power at the frequency ``f`` is
    proportional to ``1 / f ** exponent``.

    Args:
        exponent: The exponent: 0 is white noise, 1 pink noise and 2
            brown noise.
        shape: The event shape of the values of a step.

    Raises:
        TypeError: if ``exponent`` is not a number.
        ValueError: if ``exponent`` is not finite.

    Example usage:

    ```pycon

    >>> from startorch.temporal import ColoredNoise
    >>> ColoredNoise().sample(4, length=10, rng=1).shape
    torch.Size([4, 10])

    ```
    """

    def __init__(self, *, exponent: float = 1.0, shape: tuple[int, ...] = ()) -> None:
        super().__init__(shape=shape)
        validate_finite(exponent, name="exponent")
        self._exponent = float(exponent)

    @override
    def generate(
        self, size: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        noise = torch.randn(size, generator=generator, device=device)
        if 0 in size:
            return noise
        gain = _make_gain(size[1], self._exponent).to(noise)
        gain = gain.view(1, -1, *[1] * (noise.ndim - 2))
        return torch.fft.ifft(torch.fft.fft(noise, dim=1) * gain, dim=1).real


class Constant(Expr):
    r"""Implement the time series with the same value at all the steps of
    an example.

    Args:
        value: The expression of the value, without time axis.

    Raises:
        TypeError: if ``value`` does not give an expression.
        ValueError: if ``value`` has a time axis.

    Example usage:

    ```pycon

    >>> from startorch.laws import Uniform
    >>> from startorch.temporal import Constant
    >>> Constant(Uniform(2.0, 2.0)).sample(1, length=3)
    tensor([[2., 2., 2.]])

    ```
    """

    def __init__(self, value: Expr | str | float | dict) -> None:
        super().__init__()
        self._value = as_expr(value)

    @property
    @override
    def inputs(self) -> dict[str, Expr]:
        return {"value": self._value}

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        var = variables["value"]
        if var.time:
            msg = "The `value` of a constant time series cannot have a time axis"
            raise ValueError(msg)
        return replace(var, time=True)

    @override
    def compute(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        msg = "A constant time series is computed with compute_over_time"
        raise ValueError(msg)

    @override
    def compute_over_time(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        if context.length is None:
            msg = "`length` is required: a value has a time axis"
            raise ValueError(msg)
        value = values["value"]
        size = (value.shape[0], context.length, *value.shape[1:])
        return value.unsqueeze(1).expand(size).clone()


def _make_gain(length: int, exponent: float) -> torch.Tensor:
    r"""Make the gain of each frequency of a coloured noise, normalized to
    keep a variance of 1.

    Args:
        length: The number of steps, at least 1.
        exponent: The exponent of the noise.

    Returns:
        The gains, on the CPU. The one of the frequency 0 is 0.
    """
    if length == 1:
        return torch.zeros(1, device="cpu")
    frequency = torch.fft.fftfreq(length, device="cpu").abs()
    frequency[0] = 1.0
    log_gain = -0.5 * exponent * frequency.log()
    log_gain[0] = -torch.inf
    # normalize with logarithms, so large exponents do not overflow
    log_gain = log_gain - 0.5 * (torch.logsumexp(2.0 * log_gain, dim=0) - math.log(length))
    return log_gain.exp()
