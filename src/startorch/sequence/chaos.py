r"""Contain the generator of the logistic map."""

from __future__ import annotations

__all__ = ["LogisticMap"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_ge, validate_int, validate_range

from startorch.core.field import Field
from startorch.core.generator import Generator

if TYPE_CHECKING:
    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class LogisticMap(Generator):
    r"""Implement a sequence generator of the logistic map
    ``x[t+1] = r * x[t] * (1 - x[t])``, which is chaotic for most values
    of ``r`` above 3.57.

    Each sequence starts from a uniform value in ``[0, 1)``, and the
    first ``warmup`` steps are computed and discarded. The time steps
    are computed one by one in a Python loop.

    Args:
        r: The parameter of the map, in ``[0, 4]``, which keeps the
            values in ``[0, 1]``.
        warmup: The number of steps computed and discarded before the
            output.

    Raises:
        TypeError: if ``r`` is not a number or ``warmup`` is not an
            integer.
        ValueError: if ``r`` is not in ``[0, 4]`` or ``warmup`` is
            negative.

    Example usage:

    ```pycon

    >>> from startorch.sequence import LogisticMap
    >>> LogisticMap().generate((2, 5))
    tensor([[...]])

    ```
    """

    spec = Field("float", (), time=True)

    min_ndim = 2

    def __init__(self, *, r: float = 4.0, warmup: int = 100) -> None:
        super().__init__()
        validate_finite(r, name="r")
        validate_range(r, 0.0, 4.0, name="r")
        validate_int(warmup, name="warmup")
        validate_ge(warmup, 0, name="warmup")
        self._r = float(r)
        self._warmup = int(warmup)

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        value = torch.rand((size[0], *size[2:]), generator=stream.torch(device), device=device)
        values = value.new_empty(size)
        for t in range(self._warmup + size[1]):
            if t:
                # rounding can give a value slightly above 1
                value = (self._r * value * (1.0 - value)).clamp(0.0, 1.0)
            if t >= self._warmup:
                values[:, t - self._warmup] = value
        return values
