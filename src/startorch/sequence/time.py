r"""Contain functions to create generators of time steps."""

from __future__ import annotations

from coola.validation import validate_ge

__all__ = [
    "make_exponential_constant_time_diff",
    "make_exponential_time_diff",
    "make_poisson_constant_time_diff",
    "make_poisson_time_diff",
    "make_uniform_constant_time_diff",
    "make_uniform_time",
    "make_uniform_time_diff",
]

from startorch.sequence.constant import Constant
from startorch.sequence.cumsum import Cumsum
from startorch.sequence.sort import Sort
from startorch.tensor import Exponential, Poisson, Uniform


def make_exponential_constant_time_diff(rate: float = 1.0) -> Cumsum:
    r"""Create a generator of times where the time difference is constant
    in a sequence and follows an exponential distribution.

    Args:
        rate: The rate of the exponential distribution.

    Returns:
        The generator of times.

    Example usage:

    ```pycon

    >>> from startorch.sequence import make_exponential_constant_time_diff
    >>> make_exponential_constant_time_diff().generate((2, 6, 1))
    tensor([[[...]]])

    ```
    """
    return Cumsum(Constant(Exponential(rate)))


def make_exponential_time_diff(rate: float = 1.0) -> Cumsum:
    r"""Create a generator of times where the time differences follow an
    exponential distribution.

    Args:
        rate: The rate of the exponential distribution.

    Returns:
        The generator of times.

    Example usage:

    ```pycon

    >>> from startorch.sequence import make_exponential_time_diff
    >>> make_exponential_time_diff().generate((2, 6, 1))
    tensor([[[...]]])

    ```
    """
    return Cumsum(Exponential(rate))


def make_poisson_constant_time_diff(rate: float = 1.0) -> Cumsum:
    r"""Create a generator of times where the time difference is constant
    in a sequence and follows a Poisson distribution.

    Args:
        rate: The rate of the Poisson distribution.

    Returns:
        The generator of times.

    Example usage:

    ```pycon

    >>> from startorch.sequence import make_poisson_constant_time_diff
    >>> make_poisson_constant_time_diff().generate((2, 6, 1))
    tensor([[[...]]])

    ```
    """
    return Cumsum(Constant(Poisson(rate)))


def make_poisson_time_diff(rate: float = 1.0) -> Cumsum:
    r"""Create a generator of times where the time differences follow a
    Poisson distribution.

    Args:
        rate: The rate of the Poisson distribution.

    Returns:
        The generator of times.

    Example usage:

    ```pycon

    >>> from startorch.sequence import make_poisson_time_diff
    >>> make_poisson_time_diff().generate((2, 6, 1))
    tensor([[[...]]])

    ```
    """
    return Cumsum(Poisson(rate))


def make_uniform_constant_time_diff(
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

    >>> from startorch.sequence import make_uniform_constant_time_diff
    >>> make_uniform_constant_time_diff().generate((2, 6, 1))
    tensor([[[...]]])

    ```
    """
    validate_ge(min_time_diff, 0, name="min_time_diff")
    return Cumsum(Constant(Uniform(min_time_diff, max_time_diff)))


def make_uniform_time_diff(min_time_diff: float = 0.0, max_time_diff: float = 1.0) -> Cumsum:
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

    >>> from startorch.sequence import make_uniform_time_diff
    >>> make_uniform_time_diff().generate((2, 6, 1))
    tensor([[[...]]])

    ```
    """
    validate_ge(min_time_diff, 0, name="min_time_diff")
    return Cumsum(Uniform(min_time_diff, max_time_diff))


def make_uniform_time(min_time: float = 0.0, max_time: float = 1.0) -> Sort:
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

    >>> from startorch.sequence import make_uniform_time
    >>> make_uniform_time().generate((2, 6, 1))
    tensor([[[...]]])

    ```
    """
    validate_ge(min_time, 0, name="min_time")
    return Sort(Uniform(min_time, max_time))
