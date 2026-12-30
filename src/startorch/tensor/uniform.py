r"""Contain the tensor generators of the uniform family."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["AsinhUniform", "Integer", "LogUniform", "Uniform"]

import torch

from startorch.random import asinh_uniform, log_uniform, uniform
from startorch.tensor.base import (
    Full,
    TensorGenerator,
    sample_float,
    validate_constant,
    validate_constant_bounds,
)
from startorch.utils.seed import get_generator_device
from startorch.utils.validation import validate_all_finite, validate_integer, validate_positive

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
        ValueError: if a bound is not finite or ``high`` is lower than
            ``low``.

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
        validate_constant_bounds(self._low, self._high, "low", "high")
        validate_constant(self._low, validate_all_finite, "low")
        validate_constant(self._high, validate_all_finite, "high")

    def generate(self, size: Size, *, rng: torch.Generator | None = None) -> torch.Tensor:
        low = sample_float(self._low, size, rng)
        high = sample_float(self._high, size, rng)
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
        ValueError: if a bound is not finite, ``low`` is not greater than 0 or
            ``high`` is lower than ``low``.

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
        validate_constant(self._low, validate_positive, "low")
        validate_constant(self._low, validate_all_finite, "low")
        validate_constant_bounds(self._low, self._high, "low", "high")
        validate_constant(self._low, validate_all_finite, "low")
        validate_constant(self._high, validate_all_finite, "high")

    def generate(self, size: Size, *, rng: torch.Generator | None = None) -> torch.Tensor:
        low = sample_float(self._low, size, rng)
        high = sample_float(self._high, size, rng)
        return log_uniform(low, high, rng=rng)


class AsinhUniform(TensorGenerator):
    r"""Implement a tensor generator that samples values from an asinh-
    uniform distribution.

    Args:
        low: The minimum value (inclusive). It is a number, a tensor
            generator or the configuration of a tensor generator.
        high: The maximum value (exclusive).

    Raises:
        ValueError: if a bound is not finite or ``high`` is lower than
            ``low``.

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
        validate_constant_bounds(self._low, self._high, "low", "high")
        validate_constant(self._low, validate_all_finite, "low")
        validate_constant(self._high, validate_all_finite, "high")

    def generate(self, size: Size, *, rng: torch.Generator | None = None) -> torch.Tensor:
        low = sample_float(self._low, size, rng)
        high = sample_float(self._high, size, rng)
        return asinh_uniform(low, high, rng=rng)


class Integer(TensorGenerator):
    r"""Implement a tensor generator that samples integers uniformly.

    Args:
        low: The minimum value (inclusive). It is a number, a tensor
            generator or the configuration of a tensor generator.
        high: The maximum value (exclusive).

    Raises:
        ValueError: if a bound is not an integer or ``low`` is not
            lower than ``high``.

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
            # A constant generator draws no random number.
            _validate_integer_range(self._low.generate((1,)), self._high.generate((1,)))

    def generate(self, size: Size, *, rng: torch.Generator | None = None) -> torch.Tensor:
        low = self._low.generate(size, rng=rng)
        high = self._high.generate(size, rng=rng)
        _validate_integer_range(low, high)
        low, high = low.long(), high.long()
        values = torch.rand(
            size, generator=rng, dtype=torch.float64, device=get_generator_device(rng)
        )
        return low + values.mul(high - low).long()


def _validate_integer_range(low: torch.Tensor, high: torch.Tensor) -> None:
    r"""Check that each range of integers is not empty.

    Args:
        low: The minimum values (inclusive).
        high: The maximum values (exclusive).

    Raises:
        ValueError: if a value is not an integer, or if a value of
            ``low`` is not lower than its value in ``high``.
    """
    validate_integer(low, "low")
    validate_integer(high, "high")
    if torch.any(low >= high):
        msg = "All the `low` values have to be lower than their associated `high` values"
        raise ValueError(msg)
