r"""Contain the domains of the parameters."""

from __future__ import annotations

__all__ = [
    "INTEGER",
    "NON_NEGATIVE_INTEGER",
    "POSITIVE",
    "POSITIVE_BOUND",
    "POSITIVE_INTEGER",
    "POSITIVE_PROBABILITY",
    "PROBABILITY",
    "REAL",
    "Domain",
]

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Domain:
    r"""Define the values that a parameter can take.

    Args:
        finite: If ``True``, the values have to be finite.
        integer: If ``True``, the values have to be integers.
        low: The lower bound of the values.
        high: The upper bound of the values.
        low_inclusive: If ``True``, a value can be equal to ``low``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.domain import Domain
    >>> domain = Domain(low=0.0, low_inclusive=False)
    >>> domain.check(torch.tensor([1.0, 2.0]), name="std")

    ```
    """

    finite: bool = True
    integer: bool = False
    low: float = -math.inf
    high: float = math.inf
    low_inclusive: bool = True

    def contains(self, value: torch.Tensor) -> torch.Tensor:
        r"""Indicate if all the values are in the domain, without reading
        the result.

        The result stays on the device of ``value``, so several checks
        can be combined before one synchronisation with the device.

        Args:
            value: The values to check.

        Returns:
            A boolean tensor with no dimension.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.utils.domain import POSITIVE
        >>> POSITIVE.contains(torch.tensor([1.0, -1.0]))
        tensor(False)

        ```
        """
        valid = torch.ones_like(value, dtype=torch.bool)
        if self.finite:
            valid &= torch.isfinite(value)
        if self.integer and value.is_floating_point():
            valid &= value == value.trunc()
        if self.low > -math.inf:
            valid &= value >= self.low if self.low_inclusive else value > self.low
        if self.high < math.inf:
            valid &= value <= self.high
        return valid.all()

    def check(self, value: torch.Tensor, name: str) -> None:
        r"""Check that all the values are in the domain.

        Args:
            value: The values to check.
            name: The name of the values in the error message.

        Raises:
            ValueError: if a value is not in the domain. A NaN is in no
                domain with a bound, a finite or an integer constraint.

        Example usage:

        ```pycon

        >>> import torch
        >>> from startorch.utils.domain import PROBABILITY
        >>> PROBABILITY.check(torch.tensor([0.0, 0.5, 1.0]), name="prob")

        ```
        """
        if self.finite and not torch.all(torch.isfinite(value)):
            msg = f"All the `{name}` values have to be finite"
            raise ValueError(msg)
        if self.integer and value.is_floating_point() and torch.any(value != value.trunc()):
            msg = f"All the `{name}` values have to be integers"
            raise ValueError(msg)
        above = self.low == -math.inf or torch.all(
            value >= self.low if self.low_inclusive else value > self.low
        )
        below = self.high == math.inf or torch.all(value <= self.high)
        if above and below:
            return
        if self.high < math.inf:
            bracket = "[" if self.low_inclusive else "("
            expected = f"in {bracket}{self.low:g}, {self.high:g}]"
        elif self.low_inclusive:
            expected = f"greater or equal to {self.low:g}"
        else:
            expected = f"greater than {self.low:g}"
        msg = f"All the `{name}` values have to be {expected}"
        raise ValueError(msg)


REAL = Domain()
POSITIVE = Domain(low=0.0, low_inclusive=False)
PROBABILITY = Domain(low=0.0, high=1.0)
# a probability that cannot be zero
POSITIVE_PROBABILITY = Domain(low=0.0, high=1.0, low_inclusive=False)
INTEGER = Domain(integer=True)
NON_NEGATIVE_INTEGER = Domain(integer=True, low=0)
POSITIVE_INTEGER = Domain(integer=True, low=1)
# the upper bound of a positive law, which can be infinite
POSITIVE_BOUND = Domain(finite=False, low=0.0, low_inclusive=False)
