r"""Contain the tensor generators of the uniform family."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["AsinhUniform", "Integer", "LogUniform", "Uniform"]

import torch

from startorch.random import asinh_uniform, log_uniform, uniform
from startorch.tensor.base import Full, TensorGenerator, check_constant, draw_float
from startorch.utils.seed import get_generator_device
from startorch.utils.validation import check_ordered, check_positive

if TYPE_CHECKING:
    from startorch.utils.typing import Size


class Uniform(TensorGenerator):
    r"""Implement a tensor generator that samples values from a uniform
    distribution.

    Args:
        low: The minimum value (inclusive). It is a number, a tensor
            generator or the configuration of a tensor generator.
        high: The maximum value (exclusive).

    Raises:
        ValueError: if ``high`` is lower than ``low``.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Uniform
    >>> generator = Uniform(low=-1.0, high=1.0)
    >>> generator
    Uniform(
      (low): -1.0
      (high): 1.0
    )
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        low: TensorGenerator | dict | float = 0.0,
        high: TensorGenerator | dict | float = 1.0,
    ) -> None:
        super().__init__()
        self._low = TensorGenerator.resolve(low)
        self._high = TensorGenerator.resolve(high)
        _check_constant_range(self._low, self._high)

    def generate(self, size: Size, *, rng: torch.Generator | None = None) -> torch.Tensor:
        low = draw_float(self._low, size, rng)
        high = draw_float(self._high, size, rng)
        return uniform(low, high, rng=rng)


class LogUniform(TensorGenerator):
    r"""Implement a tensor generator that samples values from a log-
    uniform distribution.

    Args:
        low: The minimum value (inclusive), greater than 0. It is a
            number, a tensor generator or the configuration of a tensor
            generator.
        high: The maximum value (exclusive).

    Raises:
        ValueError: if ``low`` is not greater than 0 or if ``high`` is
            lower than ``low``.

    Example usage:

    ```pycon

    >>> from startorch.tensor import LogUniform
    >>> generator = LogUniform(low=0.1, high=10.0)
    >>> generator
    LogUniform(
      (low): 0.1
      (high): 10.0
    )
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        low: TensorGenerator | dict | float,
        high: TensorGenerator | dict | float,
    ) -> None:
        super().__init__()
        self._low = TensorGenerator.resolve(low)
        self._high = TensorGenerator.resolve(high)
        check_constant(self._low, check_positive, "low")
        _check_constant_range(self._low, self._high)

    def generate(self, size: Size, *, rng: torch.Generator | None = None) -> torch.Tensor:
        low = draw_float(self._low, size, rng)
        high = draw_float(self._high, size, rng)
        return log_uniform(low, high, rng=rng)


class AsinhUniform(TensorGenerator):
    r"""Implement a tensor generator that samples values from an asinh-
    uniform distribution.

    Args:
        low: The minimum value (inclusive). It is a number, a tensor
            generator or the configuration of a tensor generator.
        high: The maximum value (exclusive).

    Raises:
        ValueError: if ``high`` is lower than ``low``.

    Example usage:

    ```pycon

    >>> from startorch.tensor import AsinhUniform
    >>> generator = AsinhUniform(low=-10.0, high=10.0)
    >>> generator
    AsinhUniform(
      (low): -10.0
      (high): 10.0
    )
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        low: TensorGenerator | dict | float,
        high: TensorGenerator | dict | float,
    ) -> None:
        super().__init__()
        self._low = TensorGenerator.resolve(low)
        self._high = TensorGenerator.resolve(high)
        _check_constant_range(self._low, self._high)

    def generate(self, size: Size, *, rng: torch.Generator | None = None) -> torch.Tensor:
        low = draw_float(self._low, size, rng)
        high = draw_float(self._high, size, rng)
        return asinh_uniform(low, high, rng=rng)


class Integer(TensorGenerator):
    r"""Implement a tensor generator that samples integers uniformly.

    Args:
        low: The minimum value (inclusive). It is a number, a tensor
            generator or the configuration of a tensor generator.
        high: The maximum value (exclusive).

    Raises:
        ValueError: if ``low`` is not lower than ``high``.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Integer
    >>> generator = Integer(low=0, high=10)
    >>> generator
    Integer(
      (low): 0
      (high): 10
    )
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        low: TensorGenerator | dict | int,
        high: TensorGenerator | dict | int,
    ) -> None:
        super().__init__()
        self._low = TensorGenerator.resolve(low)
        self._high = TensorGenerator.resolve(high)
        if isinstance(self._low, Full) and isinstance(self._high, Full):
            _check_integer_range(
                torch.as_tensor(self._low._value), torch.as_tensor(self._high._value)
            )

    def generate(self, size: Size, *, rng: torch.Generator | None = None) -> torch.Tensor:
        low = self._low.generate(size, rng=rng).long()
        high = self._high.generate(size, rng=rng).long()
        _check_integer_range(low, high)
        values = torch.rand(
            size, generator=rng, dtype=torch.float64, device=get_generator_device(rng)
        )
        return low + values.mul(high - low).long()


def _check_constant_range(low: TensorGenerator, high: TensorGenerator) -> None:
    r"""Check the order of the bounds of a range if they are constant.

    Args:
        low: The generator of the minimum value.
        high: The generator of the maximum value.

    Raises:
        ValueError: if both values are constant and ``high`` is lower
            than ``low``.
    """
    if isinstance(low, Full) and isinstance(high, Full):
        check_ordered(torch.as_tensor(low._value), torch.as_tensor(high._value), "low", "high")


def _check_integer_range(low: torch.Tensor, high: torch.Tensor) -> None:
    r"""Check that each range of integers is not empty.

    Args:
        low: The minimum values (inclusive).
        high: The maximum values (exclusive).

    Raises:
        ValueError: if a value of ``low`` is not lower than its value
            in ``high``.
    """
    if torch.any(low >= high):
        msg = "All the `low` values have to be lower than their associated `high` values"
        raise ValueError(msg)
