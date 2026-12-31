r"""Contain the example generator of time series with change points."""

from __future__ import annotations

__all__ = ["ChangePoints"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_finite, validate_ge, validate_number, validate_range

from startorch import constants as ct
from startorch.core.rng import split
from startorch.example.base import ExampleGenerator
from startorch.utils.device import get_device
from startorch.utils.validation import validate_noise_std

if TYPE_CHECKING:
    from startorch.utils.typing import Size


class ChangePoints(ExampleGenerator):
    r"""Implement an example generator of time series with changes of
    level.

    A series is made of segments of constant level plus a Gaussian
    noise. Each step after the first one starts a new segment with the
    probability ``rate``, and the level of a segment is a Normal value of
    standard deviation ``level_std``. The generator creates the keys
    ``value`` and ``target``, 1 at the first step of each new segment and
    0 otherwise. ``size`` is ``(batch_size, seq_len)``.

    Args:
        rate: The probability of a change at each step, in ``[0, 1]``.
        level_std: The standard deviation of the levels, finite and
            non-negative.
        noise_std: The standard deviation of the noise, finite and
            non-negative.

    Raises:
        TypeError: if a parameter is not a number.
        ValueError: if a parameter is not in its range, or at generation
            if ``size`` does not have 2 dimensions.

    Example usage:

    ```pycon

    >>> from startorch.example import ChangePoints
    >>> ChangePoints().generate((2, 5))
    {'value': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    _min_ndim: ClassVar[int] = 2

    def __init__(
        self, *, rate: float = 0.05, level_std: float = 2.0, noise_std: float = 0.5
    ) -> None:
        super().__init__()
        validate_number(rate, name="rate")
        validate_range(rate, 0.0, 1.0, name="rate")
        validate_finite(level_std, name="level_std")
        validate_ge(level_std, 0, name="level_std")
        self._rate = float(rate)
        self._level_std = float(level_std)
        self._noise_std = validate_noise_std(noise_std)

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> dict[str, torch.Tensor]:
        if len(size) != 2:
            msg = f"`size` has to be (batch_size, seq_len) (received {tuple(size)})"
            raise ValueError(msg)
        device = get_device(rng)
        streams = split(rng, ["changes", "levels", "noise"])
        change = torch.rand(size, generator=streams["changes"], device=device) < self._rate
        change[:, :1] = False
        segment = change.long().cumsum(dim=1)
        levels = self._level_std * torch.randn(size, generator=streams["levels"], device=device)
        noise = self._noise_std * torch.randn(size, generator=streams["noise"], device=device)
        return {ct.VALUE: levels.gather(1, segment) + noise, ct.TARGET: change.long()}
