r"""Contain the tensor generator of the Weibull distribution."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

__all__ = ["Weibull"]


from startorch.core.domain import resolve
from startorch.random import weibull
from startorch.random.domains import DOMAINS
from startorch.tensor.base import BoundedGenerator

if TYPE_CHECKING:
    from startorch.core.generator import Generator


class Weibull(BoundedGenerator):
    r"""Implement a tensor generator that samples values from a Weibull
    distribution.

    Each parameter is a number, a tensor generator or the
    configuration of a tensor generator. The distribution is truncated
    if ``min_value`` or ``max_value`` is given.

    Args:
        concentration: The concentration (shape), greater than 0.
        scale: The scale, greater than 0.
        min_value: The optional minimum value.
        max_value: The optional maximum value.

    Raises:
        TypeError: if a parameter or a bound does not give a tensor
            generator.
        ValueError: if a constant parameter is not finite or not greater
            than 0, or if the bounds are not valid.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Weibull
    >>> generator = Weibull(concentration=2.0, max_value=3.0)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    _positive: ClassVar[bool] = True

    def __init__(
        self,
        concentration: Generator | dict | float = 1.0,
        scale: Generator | dict | float = 1.0,
        *,
        min_value: Generator | dict | float | None = None,
        max_value: Generator | dict | float | None = None,
    ) -> None:
        self._concentration = resolve(
            concentration, "concentration", DOMAINS["weibull"]["concentration"]
        )
        self._scale = resolve(scale, "scale", DOMAINS["weibull"]["scale"])
        super().__init__(
            weibull,
            {"concentration": self._concentration, "scale": self._scale},
            min_value=min_value,
            max_value=max_value,
        )
