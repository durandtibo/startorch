r"""Contain the generator of auto-regressive sequences."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["AutoRegressive"]

import torch

from startorch.tensor.base import TensorGenerator, check_constant
from startorch.utils.validation import check_positive, check_sequence_size

if TYPE_CHECKING:
    from startorch.utils.typing import Size


class AutoRegressive(TensorGenerator):
    r"""Implement a sequence generator of auto-regressive processes.

    ``x[t] = clamp(sum(coefficient * x[t-order:t]) + noise[t])`` where
    the values are clamped to ``[-max_abs_value, max_abs_value]``. The
    order is drawn once per call. The time steps are computed one by one
    in a Python loop, so it is the slowest generator.

    Args:
        value: A tensor generator, or its configuration, of the initial
            values.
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
        ValueError: if ``order`` is lower than 1, ``max_abs_value`` is
            not greater than 0 or ``warmup`` is negative.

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

    def __init__(
        self,
        *,
        value: TensorGenerator | dict | float,
        coefficient: TensorGenerator | dict | float,
        noise: TensorGenerator | dict | float,
        order: TensorGenerator | dict | int,
        max_abs_value: float,
        warmup: int = 10,
    ) -> None:
        super().__init__()
        self._value = TensorGenerator.resolve(value)
        self._coefficient = TensorGenerator.resolve(coefficient)
        self._noise = TensorGenerator.resolve(noise)
        self._order = TensorGenerator.resolve(order)
        check_constant(self._order, check_positive, "order")
        if max_abs_value <= 0.0:
            msg = f"`max_abs_value` has to be positive but received {max_abs_value}"
            raise ValueError(msg)
        self._max_abs_value = float(max_abs_value)
        if warmup < 0:
            msg = f"warmup has to be positive or zero but received {warmup}"
            raise ValueError(msg)
        self._warmup = int(warmup)

    def generate(self, size: Size, *, rng: torch.Generator | None = None) -> torch.Tensor:
        check_sequence_size(size)
        order = self._order.generate((1,), rng=rng).long()
        check_positive(order, "order")
        order = int(order.item())
        total = size[1] + order * self._warmup
        full_size = (size[0], total, *size[2:])
        x = self._value.generate(full_size, rng=rng).to(torch.get_default_dtype()).clone()
        noise = self._noise.generate(full_size, rng=rng)
        coefficients = self._coefficient.generate((size[0], order, *size[2:]), rng=rng)
        for i in range(order, total):
            x[:, i] = torch.clamp(
                torch.sum(coefficients * x[:, i - order : i], dim=1) + noise[:, i],
                min=-self._max_abs_value,
                max=self._max_abs_value,
            )
        return x[:, order * self._warmup : total]
