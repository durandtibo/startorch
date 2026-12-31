r"""Contain the tensor generators of the uniform family."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

__all__ = ["AsinhUniform", "Integer", "LogUniform", "Uniform"]

import torch

from startorch import random
from startorch.core.domain import resolve
from startorch.core.field import Field
from startorch.core.generator import Full, Generator, generate_tensor
from startorch.random import asinh_uniform, kernels, log_uniform, uniform
from startorch.random.domains import DOMAINS
from startorch.tensor.base import (
    resolve_bounds,
    sample_checked_parameters,
    sample_parameters,
    to_number,
)
from startorch.utils.domain import INTEGER
from startorch.utils.validation import validate_finite_width, validate_ordered

if TYPE_CHECKING:
    from collections.abc import Callable

    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class _UniformFamilyGenerator(Generator):
    r"""Define the base class of the generators of values sampled between
    two bounds.

    The bounds and the values of the law are drawn from separate random
    streams (``sample_parameters``).

    Args:
        law: The function that samples the law. It takes ``low``,
            ``high`` and the keyword argument ``rng``.
        low: The generator of the minimum values.
        high: The generator of the maximum values.

    Raises:
        TypeError: if a bound does not give a tensor generator.
        ValueError: if both bounds are constant and ``high`` is lower
            than ``low``.
    """

    spec = Field("float", ())

    def __init__(
        self,
        law: Callable[..., torch.Tensor],
        low: Generator,
        high: Generator,
    ) -> None:
        super().__init__()
        resolve_bounds(low, high, min_name="low", max_name="high")
        self._law = law
        self._low = low
        self._high = high

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        # a law of ``startorch.random`` has a kernel of the same name without checks
        name = getattr(self._law, "__name__", "")
        if getattr(random, name, None) is not self._law:
            (low, high), values = sample_parameters(
                size, stream, device, low=self._low, high=self._high
            )
            return self._law(low, high, rng=values.torch(device))
        (low, high), values = sample_checked_parameters(
            size,
            stream,
            device,
            name,
            {"low": self._low, "high": self._high},
            relations=partial(_check_range, name),
            conditions=partial(_range_conditions, name),
        )
        return getattr(kernels, name)(size, low, high, rng=values.torch(device))


class Uniform(_UniformFamilyGenerator):
    r"""Implement a tensor generator that samples values from a uniform
    distribution.

    Args:
        low: The minimum value (inclusive). It is a number, a tensor
            generator or the configuration of a tensor generator.
        high: The maximum value (exclusive).

    Raises:
        TypeError: if a bound does not give a tensor generator.
        ValueError: if a bound is not finite, ``high`` is lower than
            ``low`` or ``high - low`` overflows the default data type.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Uniform
    >>> generator = Uniform(low=-1.0, high=1.0)
    >>> generator
    Uniform(low=-1.0, high=1.0)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        low: Generator | dict | float = 0.0,
        high: Generator | dict | float = 1.0,
    ) -> None:
        low = resolve(low, "low", DOMAINS["uniform"]["low"])
        high = resolve(high, "high", DOMAINS["uniform"]["high"])
        super().__init__(uniform, low, high)
        if isinstance(low, Full) and isinstance(high, Full):
            validate_finite_width(
                torch.tensor(to_number(low), device="cpu"),
                torch.tensor(to_number(high), device="cpu"),
                "low",
                "high",
            )


class LogUniform(_UniformFamilyGenerator):
    r"""Implement a tensor generator that samples values from a log-
    uniform distribution.

    Args:
        low: The minimum value (inclusive), greater than 0. It is a
            number, a tensor generator or the configuration of a tensor
            generator.
        high: The maximum value (exclusive).

    Raises:
        TypeError: if a bound does not give a tensor generator.
        ValueError: if a bound is not finite, ``low`` is not greater than 0 or
            ``high`` is lower than ``low``.

    Example usage:

    ```pycon

    >>> from startorch.tensor import LogUniform
    >>> generator = LogUniform(low=0.1, high=10.0)
    >>> generator
    LogUniform(low=0.1, high=10.0)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        low: Generator | dict | float,
        high: Generator | dict | float,
    ) -> None:
        low = resolve(low, "low", DOMAINS["log_uniform"]["low"])
        high = resolve(high, "high", DOMAINS["log_uniform"]["high"])
        super().__init__(log_uniform, low, high)


class AsinhUniform(_UniformFamilyGenerator):
    r"""Implement a tensor generator that samples values from an asinh-
    uniform distribution.

    Args:
        low: The minimum value (inclusive). It is a number, a tensor
            generator or the configuration of a tensor generator.
        high: The maximum value (exclusive).

    Raises:
        TypeError: if a bound does not give a tensor generator.
        ValueError: if a bound is not finite or ``high`` is lower than
            ``low``.

    Example usage:

    ```pycon

    >>> from startorch.tensor import AsinhUniform
    >>> generator = AsinhUniform(low=-10.0, high=10.0)
    >>> generator
    AsinhUniform(low=-10.0, high=10.0)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        low: Generator | dict | float,
        high: Generator | dict | float,
    ) -> None:
        low = resolve(low, "low", DOMAINS["asinh_uniform"]["low"])
        high = resolve(high, "high", DOMAINS["asinh_uniform"]["high"])
        super().__init__(asinh_uniform, low, high)


class Integer(Generator):
    r"""Implement a tensor generator that samples integers uniformly.

    A range cannot have more than ``2**53`` integers, the number of
    values that the ``float64`` uniform sample can reach.

    Args:
        low: The minimum value (inclusive). It is a number, a tensor
            generator or the configuration of a tensor generator.
        high: The maximum value (exclusive).

    Raises:
        TypeError: if a bound does not give a tensor generator.
        ValueError: if a bound is not an integer, ``low`` is not
            lower than ``high`` or ``high - low`` is greater than
            ``2**53``.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Integer
    >>> generator = Integer(low=0, high=10)
    >>> generator
    Integer(low=0, high=10)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    spec = Field("int", ())

    def __init__(
        self,
        low: Generator | dict | int,
        high: Generator | dict | int,
    ) -> None:
        super().__init__()
        self._low = Generator.resolve_tensor(low)
        self._high = Generator.resolve_tensor(high)
        if isinstance(self._low, Full) and isinstance(self._high, Full):
            # A constant generator draws no random number.
            with torch.device("cpu"):
                _validate_integer_range(
                    generate_tensor(self._low, (1,)), generate_tensor(self._high, (1,))
                )

    def _generate(self, size: Size, *, stream: Stream, device: torch.device) -> torch.Tensor:
        if isinstance(self._low, Full) and isinstance(self._high, Full):
            # constant bounds were checked at construction
            low, high = int(self._low._value), int(self._high._value)
        else:
            values = generate_tensor(self._low, size, rng=stream.child("low"), device=device)
            other = generate_tensor(self._high, size, rng=stream.child("high"), device=device)
            _validate_integer_range(values, other)
            low, high = values.long(), other.long()
        values = torch.rand(
            size, generator=stream.child("values").torch(device), dtype=torch.float64, device=device
        )
        return values.mul(high - low).long() + low


def _range_conditions(law: str, values: dict) -> list[torch.Tensor]:
    r"""Get the conditions of the bounds of a law of the uniform family.

    Args:
        law: The name of the law.
        values: The ``low`` and ``high`` values: numbers or tensors, and
            at least one tensor.

    Returns:
        The boolean tensors with no dimension that are all ``True`` if
            the bounds are valid.
    """
    low, high = values["low"], values["high"]
    conditions = [torch.as_tensor(low <= high).all()]
    if law == "uniform":
        # the width of two finite values can overflow their data type
        conditions.append(torch.isfinite(torch.as_tensor(high - low)).all())
    return conditions


def _check_range(law: str, values: dict) -> None:
    r"""Check the bounds of a law of the uniform family.

    Args:
        law: The name of the law.
        values: The ``low`` and ``high`` values: numbers or tensors.

    Raises:
        ValueError: if a ``low`` value is higher than its ``high``
            value, or if the width of a range of the uniform law is not
            finite.
    """
    low, high = (
        torch.as_tensor(values[name], dtype=torch.get_default_dtype()) for name in ("low", "high")
    )
    validate_ordered(low, high, "low", "high")
    if law == "uniform":
        validate_finite_width(low, high, "low", "high")


def _validate_integer_range(low: torch.Tensor, high: torch.Tensor) -> None:
    r"""Check that each range of integers is not empty.

    Args:
        low: The minimum values (inclusive).
        high: The maximum values (exclusive).

    Raises:
        ValueError: if a value is not an integer, if a value of
            ``low`` is not lower than its value in ``high``, or if a
            range has more than ``2**53`` integers.
    """
    INTEGER.check(low, "low")
    INTEGER.check(high, "high")
    if torch.any(low >= high):
        msg = "All the `low` values have to be lower than their associated `high` values"
        raise ValueError(msg)
    width = high.long() - low.long()
    # A negative width is an overflow of int64.
    if torch.any((width < 0) | (width > 2**53)):
        msg = "All the `high - low` values have to be lower or equal to 2**53"
        raise ValueError(msg)
