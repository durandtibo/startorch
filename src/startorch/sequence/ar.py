r"""Contain the generator of auto-regressive sequences."""

from __future__ import annotations

from typing import TYPE_CHECKING

from coola.validation import validate_finite, validate_ge, validate_gt, validate_int

__all__ = ["AutoRegressive"]

import torch

from startorch.core.domain import resolve
from startorch.core.field import Field
from startorch.core.generator import Generator, generate_tensor
from startorch.tensor.base import sample_int
from startorch.utils.domain import POSITIVE_INTEGER, REAL

if TYPE_CHECKING:
    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class AutoRegressive(Generator):
    r"""Implement a sequence generator of auto-regressive processes.

    ``x[t] = clamp(sum(coefficient * x[t-order:t]) + noise[t])`` where
    the values are clamped to ``[-max_abs_value, max_abs_value]``. The
    order is drawn once per call. The initial values are clamped too.
    The time steps are computed one by one
    in a Python loop, so it is the slowest generator.

    Args:
        value: A tensor generator, or its configuration, of the initial
            values. It is called with the size
            ``(batch_size, order, *)``.
        coefficient: A tensor generator, or its configuration, of the
            coefficients. It is called with the size
            ``(batch_size, order, *)``.
        noise: A tensor generator, or its configuration, of the noise.
        order: The order of the process: an integer, a tensor generator
            or its configuration.
        max_abs_value: The maximum absolute value.
        warmup: The number of cycles of ``order`` steps computed and
            discarded before the output.

    Raises:
        TypeError: if an argument does not give a tensor generator,
            ``max_abs_value`` is not a number or ``warmup`` is not an
            integer.
        ValueError: if a constant ``value``, ``coefficient`` or
            ``noise`` is not finite, ``order`` is lower than 1,
            ``max_abs_value`` is not greater than 0 or ``warmup`` is
            negative.

    Example usage:

    ```pycon

    >>> from startorch.sequence import AutoRegressive
    >>> from startorch.tensor import Normal, Uniform
    >>> generator = AutoRegressive(
    ...     value=Normal(),
    ...     coefficient=Uniform(-1.0, 1.0),
    ...     noise=0.0,
    ...     order=2,
    ...     max_abs_value=10.0,
    ... )
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    spec = Field("float", (), time=True)

    min_ndim = 2

    def __init__(
        self,
        *,
        value: Generator | dict | float,
        coefficient: Generator | dict | float,
        noise: Generator | dict | float,
        order: Generator | dict | int,
        max_abs_value: float,
        warmup: int = 10,
    ) -> None:
        super().__init__()
        self._value = resolve(value, "value", REAL)
        self._coefficient = resolve(coefficient, "coefficient", REAL)
        self._noise = resolve(noise, "noise", REAL)
        self._order = resolve(order, "order", POSITIVE_INTEGER)
        validate_finite(max_abs_value, name="max_abs_value")
        validate_gt(max_abs_value, 0, name="max_abs_value")
        self._max_abs_value = float(max_abs_value)
        validate_int(warmup, name="warmup")
        validate_ge(warmup, 0, name="warmup")
        self._warmup = warmup

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        order = sample_int(
            self._order, stream.child("order"), name="order", domain=POSITIVE_INTEGER
        )
        total = size[1] + order * self._warmup
        full_size = (size[0], total, *size[2:])
        x = torch.empty(full_size, device=device)
        # Only the first ``order`` values are used (fewer if the output is shorter).
        value = generate_tensor(
            self._value, (size[0], order, *size[2:]), rng=stream.child("value"), device=device
        )[:, :total]
        x[:, :order] = value.to(x.dtype).clamp(min=-self._max_abs_value, max=self._max_abs_value)
        noise = generate_tensor(self._noise, full_size, rng=stream.child("noise"), device=device)
        coefficients = generate_tensor(
            self._coefficient,
            (size[0], order, *size[2:]),
            rng=stream.child("coefficient"),
            device=device,
        )
        for i in range(order, total):
            x[:, i] = torch.clamp(
                torch.sum(coefficients * x[:, i - order : i], dim=1) + noise[:, i],
                min=-self._max_abs_value,
                max=self._max_abs_value,
            )
        return x[:, order * self._warmup : total]
