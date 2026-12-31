r"""Contain the tensor generator of the Laplace distribution."""

from __future__ import annotations

__all__ = ["Laplace"]


from typing import TYPE_CHECKING

from startorch.core.domain import resolve
from startorch.random import laplace
from startorch.random.domains import DOMAINS
from startorch.tensor.base import BoundedGenerator

if TYPE_CHECKING:
    from startorch.core.generator import Generator


class Laplace(BoundedGenerator):
    r"""Implement a tensor generator that samples values from a Laplace
    distribution.

    Each parameter is a number, a tensor generator or the
    configuration of a tensor generator. The distribution is truncated
    if ``min_value`` or ``max_value`` is given.

    Args:
        loc: The location of the distribution.
        scale: The scale, greater than 0.
        min_value: The optional minimum value.
        max_value: The optional maximum value.

    Raises:
        TypeError: if a parameter or a bound does not give a tensor
            generator.
        ValueError: if a constant ``loc`` or ``scale`` is not finite, if
            ``scale`` is not greater than 0 or if the bounds are not
            valid.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Laplace
    >>> generator = Laplace(loc=0.0, scale=1.0, min_value=-2.0, max_value=2.0)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        loc: Generator | dict | float = 0.0,
        scale: Generator | dict | float = 1.0,
        *,
        min_value: Generator | dict | float | None = None,
        max_value: Generator | dict | float | None = None,
    ) -> None:
        self._loc = resolve(loc, "loc", DOMAINS["laplace"]["loc"])
        self._scale = resolve(scale, "scale", DOMAINS["laplace"]["scale"])
        super().__init__(
            laplace,
            {"loc": self._loc, "scale": self._scale},
            min_value=min_value,
            max_value=max_value,
        )
