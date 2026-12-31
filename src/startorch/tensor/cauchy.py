r"""Contain the tensor generators of the Cauchy family."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

__all__ = ["Cauchy", "HalfCauchy"]


from startorch.core.domain import resolve
from startorch.random import cauchy, half_cauchy
from startorch.random.domains import DOMAINS
from startorch.tensor.base import BoundedGenerator

if TYPE_CHECKING:
    from startorch.core.generator import Generator


class Cauchy(BoundedGenerator):
    r"""Implement a tensor generator that samples values from a Cauchy distribution.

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

    >>> from startorch.tensor import Cauchy
    >>> generator = Cauchy(loc=0.0, scale=1.0, min_value=-2.0, max_value=2.0)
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
        self._loc = resolve(loc, "loc", DOMAINS["cauchy"]["loc"])
        self._scale = resolve(scale, "scale", DOMAINS["cauchy"]["scale"])
        super().__init__(
            cauchy,
            {"loc": self._loc, "scale": self._scale},
            min_value=min_value,
            max_value=max_value,
        )


class HalfCauchy(BoundedGenerator):
    r"""Implement a tensor generator that samples values from a half-Cauchy distribution.

    Each parameter is a number, a tensor generator or the
    configuration of a tensor generator. The distribution is truncated
    if ``min_value`` or ``max_value`` is given.

    Args:
        scale: The scale, greater than 0.
        min_value: The optional minimum value.
        max_value: The optional maximum value.

    Raises:
        TypeError: if ``scale`` or a bound does not give a tensor generator.
        ValueError: if a constant parameter is not finite, if ``scale`` is not
            greater than 0 or if the bounds are not valid.

    Example usage:

    ```pycon

    >>> from startorch.tensor import HalfCauchy
    >>> generator = HalfCauchy(scale=1.0, max_value=4.0)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    _positive: ClassVar[bool] = True

    def __init__(
        self,
        scale: Generator | dict | float = 1.0,
        *,
        min_value: Generator | dict | float | None = None,
        max_value: Generator | dict | float | None = None,
    ) -> None:
        self._scale = resolve(scale, "scale", DOMAINS["half_cauchy"]["scale"])
        super().__init__(
            half_cauchy, {"scale": self._scale}, min_value=min_value, max_value=max_value
        )
