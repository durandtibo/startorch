r"""Contain utility functions to validate values."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = [
    "check_feature_size",
    "check_integer_ge",
    "check_interval",
    "check_num_examples",
    "check_ordered",
    "check_positive",
    "check_same_shape",
    "check_sequence_size",
    "check_std",
]

from typing import Any

import torch

if TYPE_CHECKING:
    from startorch.utils.typing import Size


def check_positive(value: torch.Tensor, name: str) -> None:
    r"""Check if all the values of a tensor are greater than 0.

    Args:
        value: The tensor to check.
        name: The variable name.

    Raises:
        ValueError: if at least one value is not greater than 0.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import check_positive
    >>> check_positive(torch.tensor([1.0, 2.0]), name="scale")

    ```
    """
    if torch.any(value <= 0):
        msg = f"All the `{name}` values have to be greater than 0"
        raise ValueError(msg)


def check_ordered(low: torch.Tensor, high: torch.Tensor, low_name: str, high_name: str) -> None:
    r"""Check if each value of a tensor is lower or equal to the
    associated value of another tensor.

    Args:
        low: The tensor with the lower values.
        high: The tensor with the upper values.
        low_name: The variable name of ``low``.
        high_name: The variable name of ``high``.

    Raises:
        ValueError: if at least one value of ``low`` is higher than
            its associated value in ``high``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import check_ordered
    >>> check_ordered(torch.tensor([1.0]), torch.tensor([2.0]), "low", "high")

    ```
    """
    if torch.any(high < low):
        msg = (
            f"Found at least one value in `{low_name}` that is higher than its associated "
            f"value in `{high_name}`"
        )
        raise ValueError(msg)


def check_same_shape(**tensors: torch.Tensor) -> None:
    r"""Check if all the tensors have the same shape.

    Args:
        **tensors: The tensors to check, by variable name.

    Raises:
        ValueError: if the shapes are not all equal.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import check_same_shape
    >>> check_same_shape(loc=torch.zeros(2), scale=torch.ones(2))

    ```
    """
    if len({tensor.shape for tensor in tensors.values()}) > 1:
        shapes = "  ".join(f"{name}={tensor.shape}" for name, tensor in tensors.items())
        msg = f"Incorrect shapes. The shapes of all the input tensors must be equal: {shapes}"
        raise ValueError(msg)


def check_sequence_size(size: Size) -> None:
    r"""Check if a size has a batch and a sequence dimension.

    Args:
        size: The shape ``(batch_size, seq_len, *)`` of a batch of
            sequences.

    Raises:
        ValueError: if ``size`` has less than 2 dimensions.

    Example usage:

    ```pycon

    >>> from startorch.utils.validation import check_sequence_size
    >>> check_sequence_size((4, 12))

    ```
    """
    if len(size) < 2:
        msg = (
            "The size of a batch of sequences has to have at least 2 dimensions "
            f"(batch_size, seq_len, *) but received {tuple(size)}"
        )
        raise ValueError(msg)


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
