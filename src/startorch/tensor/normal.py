r"""Contain the tensor generators of the Normal family."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

__all__ = ["HalfNormal", "LogNormal", "Normal"]


from startorch.core.domain import resolve
from startorch.random import half_normal, log_normal, normal
from startorch.random.domains import DOMAINS
from startorch.tensor.base import BoundedGenerator

if TYPE_CHECKING:
    from startorch.core.generator import Generator


class Normal(BoundedGenerator):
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
        TypeError: if a parameter or a bound does not give a tensor
            generator.
        ValueError: if a constant ``mean`` or ``std`` is not finite, if ``std``
            is not greater than 0 or if the bounds are not valid.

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
        mean: Generator | dict | float = 0.0,
        std: Generator | dict | float = 1.0,
        *,
        min_value: Generator | dict | float | None = None,
        max_value: Generator | dict | float | None = None,
    ) -> None:
        self._mean = resolve(mean, "mean", DOMAINS["normal"]["mean"])
        self._std = resolve(std, "std", DOMAINS["normal"]["std"])
        super().__init__(
            normal, {"mean": self._mean, "std": self._std}, min_value=min_value, max_value=max_value
        )


class HalfNormal(BoundedGenerator):
    r"""Implement a tensor generator that samples values from a half-Normal distribution.

    Each parameter is a number, a tensor generator or the
    configuration of a tensor generator. The distribution is truncated
    if ``min_value`` or ``max_value`` is given.

    Args:
        std: The standard deviation, greater than 0.
        min_value: The optional minimum value.
        max_value: The optional maximum value.

    Raises:
        TypeError: if ``std`` or a bound does not give a tensor generator.
        ValueError: if a constant parameter is not finite, if ``std`` is not
            greater than 0 or if the bounds are not valid.

    Example usage:

    ```pycon

    >>> from startorch.tensor import HalfNormal
    >>> generator = HalfNormal(std=1.0, max_value=3.0)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    _positive: ClassVar[bool] = True

    def __init__(
        self,
        std: Generator | dict | float = 1.0,
        *,
        min_value: Generator | dict | float | None = None,
        max_value: Generator | dict | float | None = None,
    ) -> None:
        self._std = resolve(std, "std", DOMAINS["half_normal"]["std"])
        super().__init__(half_normal, {"std": self._std}, min_value=min_value, max_value=max_value)


class LogNormal(BoundedGenerator):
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
        TypeError: if a parameter or a bound does not give a tensor
            generator.
        ValueError: if a constant parameter is not finite, if ``std`` is not
            greater than 0 or if the bounds are not valid.

    Example usage:

    ```pycon

    >>> from startorch.tensor import LogNormal
    >>> generator = LogNormal(mean=0.0, std=1.0, max_value=5.0)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    _positive: ClassVar[bool] = True

    def __init__(
        self,
        mean: Generator | dict | float = 0.0,
        std: Generator | dict | float = 1.0,
        *,
        min_value: Generator | dict | float | None = None,
        max_value: Generator | dict | float | None = None,
    ) -> None:
        self._mean = resolve(mean, "mean", DOMAINS["log_normal"]["mean"])
        self._std = resolve(std, "std", DOMAINS["log_normal"]["std"])
        super().__init__(
            log_normal,
            {"mean": self._mean, "std": self._std},
            min_value=min_value,
            max_value=max_value,
        )
