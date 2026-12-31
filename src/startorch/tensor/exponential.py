r"""Contain the tensor generator of the Exponential distribution."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

__all__ = ["Exponential"]


from startorch.core.domain import resolve
from startorch.random import exponential
from startorch.random.domains import DOMAINS
from startorch.tensor.base import BoundedGenerator

if TYPE_CHECKING:
    from startorch.core.generator import Generator


class Exponential(BoundedGenerator):
    r"""Implement a tensor generator that samples values from an Exponential distribution.

    Each parameter is a number, a tensor generator or the
    configuration of a tensor generator. The distribution is truncated
    if ``min_value`` or ``max_value`` is given.

    Args:
        rate: The rate, greater than 0.
        min_value: The optional minimum value.
        max_value: The optional maximum value.

    Raises:
        TypeError: if ``rate`` or a bound does not give a tensor generator.
        ValueError: if ``rate`` is not finite or not greater than 0, or if the
            bounds are not valid.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Exponential
    >>> generator = Exponential(rate=1.0, max_value=5.0)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    _positive: ClassVar[bool] = True

    def __init__(
        self,
        rate: Generator | dict | float = 1.0,
        *,
        min_value: Generator | dict | float | None = None,
        max_value: Generator | dict | float | None = None,
    ) -> None:
        self._rate = resolve(rate, "rate", DOMAINS["exponential"]["rate"])
        super().__init__(
            exponential, {"rate": self._rate}, min_value=min_value, max_value=max_value
        )
