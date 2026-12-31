r"""Contain the generator of colored noise."""

from __future__ import annotations

__all__ = ["ColoredNoise"]

import math
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite

from startorch.core.field import Field
from startorch.core.generator import Generator

if TYPE_CHECKING:
    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class ColoredNoise(Generator):
    r"""Implement a sequence generator of colored noise, whose power at
    the frequency ``f`` is proportional to ``1 / f ** exponent``.

    The exponent 0 gives white noise, 1 pink noise and 2 brown noise.
    Standard Normal values are filtered along the time dimension in the
    frequency domain. The constant component is removed, so each
    sequence has a zero mean, and the filter is scaled so that the
    expected variance of a value is 1. The sequences are periodic. A
    sequence of length 1 only has the constant component, so its value
    is 0.

    Args:
        exponent: The exponent of the power spectrum, a finite number.

    Raises:
        TypeError: if ``exponent`` is not a number.
        ValueError: if ``exponent`` is not finite.

    Example usage:

    ```pycon

    >>> from startorch.sequence import ColoredNoise
    >>> ColoredNoise(exponent=2.0).generate((2, 5))
    tensor([[...]])

    ```
    """

    spec = Field("float", (), time=True)

    min_ndim = 2

    def __init__(self, *, exponent: float = 1.0) -> None:
        super().__init__()
        validate_finite(exponent, name="exponent")
        self._exponent = float(exponent)

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        noise = torch.randn(size, generator=stream.torch(device), device=device)
        if 0 in size:
            return noise
        gain = _make_gain(size[1], self._exponent).to(noise)
        gain = gain.view(1, -1, *[1] * (noise.ndim - 2))
        return torch.fft.ifft(torch.fft.fft(noise, dim=1) * gain, dim=1).real


def _make_gain(length: int, exponent: float) -> torch.Tensor:
    r"""Make the gain of the filter of a colored noise at each frequency.

    Args:
        length: The number of time steps, at least 1.
        exponent: The exponent of the power spectrum.

    Returns:
        The gain of each frequency of a discrete Fourier transform, on
            the CPU. It is 0 for the constant component, and the mean of
            its square is 1 if ``length`` is at least 2.
    """
    frequency = torch.fft.fftfreq(length, device="cpu").abs()
    frequency[0] = 1.0
    log_gain = -0.5 * exponent * frequency.log()
    log_gain[0] = -torch.inf
    if length == 1:
        return torch.zeros(1)
    # normalize with logarithms, so large exponents do not overflow
    log_gain = log_gain - 0.5 * (torch.logsumexp(2.0 * log_gain, dim=0) - math.log(length))
    return log_gain.exp()
