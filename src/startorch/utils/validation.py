r"""Contain utility functions to validate values."""

from __future__ import annotations

__all__ = [
    "check_feature_size",
    "check_integer_ge",
    "check_interval",
    "check_num_examples",
    "check_std",
]

from typing import Any


def check_feature_size(value: int | Any, low: int = 1) -> None:
    r"""Check if the given value is a valid feature size i.e. number of
    features.

    Args:
        value: The value to check.
        low: The minimum value (inclusive).

    Raises:
        TypeError: if the input is not an integer (a ``bool`` is rejected).
        RuntimeError: if the value is not greater than 0

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import check_feature_size
    >>> check_feature_size(5)

    ```
    """
    check_integer_ge(value, name="feature_size", low=low)


def check_interval(value: float | Any, low: float, high: float, name: str) -> None:
    r"""Check if the given value is an interval.

    Args:
        value: The value to check.
        low: The minimum value (inclusive).
        high: The maximum value (exclusive).
        name: The variable name.

    Raises:
        TypeError: if the input is not an integer or float (a ``bool`` is rejected).
        RuntimeError: if the value is not in the interval

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import check_interval
    >>> check_interval(1, low=-1.0, high=2.0, name="my_variable")

    ```
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"Incorrect type for {name}. Expected an integer or float but received {type(value)}"
        raise TypeError(msg)
    if value < low or value >= high:
        msg = (
            f"Incorrect value for {name}. Expected a value in interval [{low}, {high}) "
            f"but received {value}"
        )
        raise RuntimeError(msg)


def check_num_examples(value: int | Any) -> None:
    r"""Check if the given value is a valid number of examples.

    Args:
        value: The value to check.

    Raises:
        TypeError: if the input is not an integer (a ``bool`` is rejected).
        RuntimeError: if the value is not greater than 0

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import check_num_examples
    >>> check_num_examples(5)

    ```
    """
    check_integer_ge(value, low=1, name="num_examples")


def check_integer_ge(value: int | Any, low: int, name: str) -> None:
    r"""Check if the given value is a valid positive integer.

    Args:
        value: The value to check.
        low: The minimum value (inclusive).
        name: The variable name.

    Raises:
        TypeError: if the input is not an integer (a ``bool`` is rejected).
        RuntimeError: if the value is not greater than 0

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import check_integer_ge
    >>> check_integer_ge(5, low=0, name="feature_size")

    ```
    """
    if isinstance(value, bool) or not isinstance(value, int):
        msg = f"Incorrect type for {name}. Expected an integer but received {type(value)}"
        raise TypeError(msg)
    if value < low:
        msg = (
            f"Incorrect value for {name}. Expected a value greater or equal to {low} but "
            f"received {value}"
        )
        raise RuntimeError(msg)


def check_std(value: float | Any, name: str = "std") -> None:
    r"""Check if the given value is a valid standard deviation.

    Args:
        value: The value to check.
        name: The variable name.

    Raises:
        TypeError: if the input is not an integer or float (a ``bool`` is rejected).
        RuntimeError: if the value is negative (0 is valid: it means no noise).

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import check_std
    >>> check_std(1.2)

    ```
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"Incorrect type for {name}. Expected an integer or float but received {type(value)}"
        raise TypeError(msg)
    if value < 0:
        msg = (
            f"Incorrect value for {name}. Expected a value greater or equal to 0 but "
            f"received {value}"
        )
        raise RuntimeError(msg)
