r"""Contain functions to create generators of time steps."""

from __future__ import annotations

__all__ = [
    "create_exponential_constant_time_diff",
    "create_exponential_time_diff",
    "create_poisson_constant_time_diff",
    "create_poisson_time_diff",
    "create_uniform_constant_time_diff",
    "create_uniform_time",
    "create_uniform_time_diff",
]

from startorch.sequence.constant import Constant
from startorch.sequence.cumsum import Cumsum
from startorch.sequence.sort import Sort
from startorch.tensor import Exponential, Poisson, Uniform


def create_exponential_constant_time_diff(rate: float = 1.0) -> Cumsum:
    r"""Create a generator of times where the time difference is constant
    in a sequence and follows an exponential distribution.

    Args:
        rate: The rate of the exponential distribution.

    Returns:
        The generator of times.

    Example usage:

    ```pycon

    >>> from startorch.sequence import create_exponential_constant_time_diff
    >>> create_exponential_constant_time_diff().generate((2, 6, 1))
    tensor([[[...]]])

    ```
    """
    return Cumsum(Constant(Exponential(rate)))


def create_exponential_time_diff(rate: float = 1.0) -> Cumsum:
    r"""Create a generator of times where the time differences follow an
    exponential distribution.

    Args:
        rate: The rate of the exponential distribution.

    Returns:
        The generator of times.

    Example usage:

    ```pycon

    >>> from startorch.sequence import create_exponential_time_diff
    >>> create_exponential_time_diff().generate((2, 6, 1))
    tensor([[[...]]])

    ```
    """
    return Cumsum(Exponential(rate))


def create_poisson_constant_time_diff(rate: float = 1.0) -> Cumsum:
    r"""Create a generator of times where the time difference is constant
    in a sequence and follows a Poisson distribution.

    Args:
        rate: The rate of the Poisson distribution.

    Returns:
        The generator of times.

    Example usage:

    ```pycon

    >>> from startorch.sequence import create_poisson_constant_time_diff
    >>> create_poisson_constant_time_diff().generate((2, 6, 1))
    tensor([[[...]]])

    ```
    """
    return Cumsum(Constant(Poisson(rate)))


def create_poisson_time_diff(rate: float = 1.0) -> Cumsum:
    r"""Create a generator of times where the time differences follow a
    Poisson distribution.

    Args:
        rate: The rate of the Poisson distribution.

    Returns:
        The generator of times.

    Example usage:

    ```pycon

    >>> from startorch.sequence import create_poisson_time_diff
    >>> create_poisson_time_diff().generate((2, 6, 1))
    tensor([[[...]]])

    ```
    """
    return Cumsum(Poisson(rate))


def create_uniform_constant_time_diff(
    min_time_diff: float = 0.0, max_time_diff: float = 1.0
) -> Cumsum:
    r"""Create a generator of times where the time difference is constant
    in a sequence and follows a uniform distribution.

    Args:
        min_time_diff: The minimum time difference.
        max_time_diff: The maximum time difference.

    Returns:
        The generator of times.

    Raises:
        ValueError: if ``min_time_diff`` is negative or higher than
            ``max_time_diff``.

    Example usage:

    ```pycon

    >>> from startorch.sequence import create_uniform_constant_time_diff
    >>> create_uniform_constant_time_diff().generate((2, 6, 1))
    tensor([[[...]]])

    ```
    """
    _check_non_negative(min_time_diff, "min_time_diff")
    return Cumsum(Constant(Uniform(min_time_diff, max_time_diff)))


def create_uniform_time_diff(min_time_diff: float = 0.0, max_time_diff: float = 1.0) -> Cumsum:
    r"""Create a generator of times where the time differences follow a
    uniform distribution.

    Args:
        min_time_diff: The minimum time difference.
        max_time_diff: The maximum time difference.

    Returns:
        The generator of times.

    Raises:
        ValueError: if ``min_time_diff`` is negative or higher than
            ``max_time_diff``.

    Example usage:

    ```pycon

    >>> from startorch.sequence import create_uniform_time_diff
    >>> create_uniform_time_diff().generate((2, 6, 1))
    tensor([[[...]]])

    ```
    """
    _check_non_negative(min_time_diff, "min_time_diff")
    return Cumsum(Uniform(min_time_diff, max_time_diff))


def create_uniform_time(min_time: float = 0.0, max_time: float = 1.0) -> Sort:
    r"""Create a generator of sorted times that follow a uniform
    distribution.

    Args:
        min_time: The minimum time.
        max_time: The maximum time.

    Returns:
        The generator of times.

    Raises:
        ValueError: if ``min_time`` is negative or higher than
            ``max_time``.

    Example usage:

    ```pycon

    >>> from startorch.sequence import create_uniform_time
    >>> create_uniform_time().generate((2, 6, 1))
    tensor([[[...]]])

    ```
    """
    _check_non_negative(min_time, "min_time")
    return Sort(Uniform(min_time, max_time))


def _check_non_negative(value: float, name: str) -> None:
    r"""Check that a time is not negative.

    Args:
        value: The value to check.
        name: The variable name.

    Raises:
        ValueError: if the value is negative.
    """
    if value < 0:
        msg = f"{name} has to be greater or equal to 0 (received: {value})"
        raise ValueError(msg)
