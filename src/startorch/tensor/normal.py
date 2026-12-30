r"""Contain the tensor generators of the Normal family."""

from __future__ import annotations

__all__ = ["HalfNormal", "LogNormal", "Normal"]

from typing import TYPE_CHECKING

from startorch.random import half_normal, log_normal, normal
from startorch.tensor.base import TensorGenerator, check_constant, draw_float
from startorch.tensor.utils import check_constant_bounds
from startorch.utils.validation import check_positive

if TYPE_CHECKING:
    import torch


class Normal(TensorGenerator):
    r"""Implement a tensor generator that samples values from a Normal distribution.

    Each parameter is a number, a tensor generator or the
    configuration of a tensor generator. The distribution is truncated
    if ``min_value`` or ``max_value`` is given.

    Args:
        mean: The mean of the distribution.
        std: The standard deviation, greater than 0.
        min_value: The optional minimum value.
        max_value: The optional maximum value.

    Raises:
        ValueError: if ``std`` is not greater than 0 or if ``min_value`` is higher than
            ``max_value``.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Normal
    >>> generator = Normal(mean=0.0, std=1.0, min_value=-2.0, max_value=2.0)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        mean: TensorGenerator | dict | float = 0.0,
        std: TensorGenerator | dict | float = 1.0,
        min_value: TensorGenerator | dict | float | None = None,
        max_value: TensorGenerator | dict | float | None = None,
    ) -> None:
        super().__init__()
        self._mean = TensorGenerator.resolve(mean)
        self._std = TensorGenerator.resolve(std)
        self._min_value = None if min_value is None else TensorGenerator.resolve(min_value)
        self._max_value = None if max_value is None else TensorGenerator.resolve(max_value)
        check_constant(self._std, check_positive, "std")
        check_constant_bounds(self._min_value, self._max_value)

    def generate(
        self, size: tuple[int, ...], *, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        mean = draw_float(self._mean, size, rng)
        std = draw_float(self._std, size, rng)
        return normal(
            mean,
            std,
            min_value=draw_float(self._min_value, size, rng),
            max_value=draw_float(self._max_value, size, rng),
            rng=rng,
        )


class HalfNormal(TensorGenerator):
    r"""Implement a tensor generator that samples values from a half-Normal distribution.

    Each parameter is a number, a tensor generator or the
    configuration of a tensor generator. The distribution is truncated
    if ``min_value`` or ``max_value`` is given.

    Args:
        std: The standard deviation, greater than 0.
        min_value: The optional minimum value.
        max_value: The optional maximum value.

    Raises:
        ValueError: if ``std`` is not greater than 0 or if the bounds are not valid.

    Example usage:

    ```pycon

    >>> from startorch.tensor import HalfNormal
    >>> generator = HalfNormal(std=1.0, max_value=3.0)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        std: TensorGenerator | dict | float = 1.0,
        min_value: TensorGenerator | dict | float | None = None,
        max_value: TensorGenerator | dict | float | None = None,
    ) -> None:
        super().__init__()
        self._std = TensorGenerator.resolve(std)
        self._min_value = None if min_value is None else TensorGenerator.resolve(min_value)
        self._max_value = None if max_value is None else TensorGenerator.resolve(max_value)
        check_constant(self._std, check_positive, "std")
        check_constant_bounds(self._min_value, self._max_value)

    def generate(
        self, size: tuple[int, ...], *, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        std = draw_float(self._std, size, rng)
        return half_normal(
            std,
            min_value=draw_float(self._min_value, size, rng),
            max_value=draw_float(self._max_value, size, rng),
            rng=rng,
        )


class LogNormal(TensorGenerator):
    r"""Implement a tensor generator that samples values from a log-Normal distribution.

    Each parameter is a number, a tensor generator or the
    configuration of a tensor generator. The distribution is truncated
    if ``min_value`` or ``max_value`` is given.

    Args:
        mean: The mean of the underlying Normal distribution.
        std: The standard deviation of the underlying Normal
            distribution, greater than 0.
        min_value: The optional minimum value.
        max_value: The optional maximum value.

    Raises:
        ValueError: if ``std`` is not greater than 0 or if the bounds are not valid.

    Example usage:

    ```pycon

    >>> from startorch.tensor import LogNormal
    >>> generator = LogNormal(mean=0.0, std=1.0, max_value=5.0)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        mean: TensorGenerator | dict | float = 0.0,
        std: TensorGenerator | dict | float = 1.0,
        min_value: TensorGenerator | dict | float | None = None,
        max_value: TensorGenerator | dict | float | None = None,
    ) -> None:
        super().__init__()
        self._mean = TensorGenerator.resolve(mean)
        self._std = TensorGenerator.resolve(std)
        self._min_value = None if min_value is None else TensorGenerator.resolve(min_value)
        self._max_value = None if max_value is None else TensorGenerator.resolve(max_value)
        check_constant(self._std, check_positive, "std")
        check_constant_bounds(self._min_value, self._max_value)

    def generate(
        self, size: tuple[int, ...], *, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        mean = draw_float(self._mean, size, rng)
        std = draw_float(self._std, size, rng)
        return log_normal(
            mean,
            std,
            min_value=draw_float(self._min_value, size, rng),
            max_value=draw_float(self._max_value, size, rng),
            rng=rng,
        )
