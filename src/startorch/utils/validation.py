r"""Contain utility functions to validate tensors and sizes.

The checks of scalar values are in ``coola.validation``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = [
    "validate_all_finite",
    "validate_integer",
    "validate_ordered",
    "validate_positive",
    "validate_same_shape",
    "validate_sequence_size",
]

import torch

if TYPE_CHECKING:
    from startorch.utils.typing import Size


def validate_all_finite(value: torch.Tensor, name: str) -> None:
    r"""Check that all the values of a tensor are finite.

    Args:
        value: The tensor to check.
        name: The variable name.

    Raises:
        ValueError: if at least one value is ``nan`` or infinite.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import validate_all_finite
    >>> validate_all_finite(torch.tensor([1.0, 2.0]), name="mean")

    ```
    """
    if not torch.all(torch.isfinite(value)):
        msg = f"All the `{name}` values have to be finite"
        raise ValueError(msg)


def validate_integer(value: torch.Tensor, name: str, *, low: int | None = None) -> None:
    r"""Check that all the values of a tensor are integers.

    A floating value without fractional part, such as ``2.0``, is an
    integer.

    Args:
        value: The tensor to check.
        name: The variable name.
        low: The minimum value (inclusive), or ``None``.

    Raises:
        ValueError: if at least one value is not a finite integer or is
            lower than ``low``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import validate_integer
    >>> validate_integer(torch.tensor([1.0, 2.0]), name="period", low=1)

    ```
    """
    if value.is_floating_point():
        validate_all_finite(value, name)
        if torch.any(value != value.trunc()):
            msg = f"All the `{name}` values have to be integers"
            raise ValueError(msg)
    if low is not None and torch.any(value < low):
        msg = f"All the `{name}` values have to be greater or equal to {low}"
        raise ValueError(msg)


def validate_ordered(low: torch.Tensor, high: torch.Tensor, low_name: str, high_name: str) -> None:
    r"""Check if each value of a tensor is lower or equal to the
    associated value of another tensor.

    Args:
        low: The tensor with the lower values.
        high: The tensor with the upper values.
        low_name: The variable name of ``low``.
        high_name: The variable name of ``high``.

    Raises:
        ValueError: if at least one value of ``low`` is higher than
            its associated value in ``high``, or if a value is ``nan``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import validate_ordered
    >>> validate_ordered(torch.tensor([1.0]), torch.tensor([2.0]), "low", "high")

    ```
    """
    for value, name in ((low, low_name), (high, high_name)):
        if torch.any(torch.isnan(value)):
            msg = f"The `{name}` values cannot be nan"
            raise ValueError(msg)
    if torch.any(high < low):
        msg = (
            f"Found at least one value in `{low_name}` that is higher than its associated "
            f"value in `{high_name}`"
        )
        raise ValueError(msg)


def validate_positive(value: torch.Tensor, name: str) -> None:
    r"""Check if all the values of a tensor are greater than 0.

    Args:
        value: The tensor to check.
        name: The variable name.

    Raises:
        ValueError: if at least one value is not greater than 0
            (``nan`` is not).

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import validate_positive
    >>> validate_positive(torch.tensor([1.0, 2.0]), name="scale")

    ```
    """
    if not torch.all(value > 0):
        msg = f"All the `{name}` values have to be greater than 0"
        raise ValueError(msg)


def validate_same_shape(**tensors: torch.Tensor) -> None:
    r"""Check if all the tensors have the same shape.

    Args:
        **tensors: The tensors to check, by variable name.

    Raises:
        ValueError: if the shapes are not all equal.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.validation import validate_same_shape
    >>> validate_same_shape(loc=torch.zeros(2), scale=torch.ones(2))

    ```
    """
    if len({tensor.shape for tensor in tensors.values()}) > 1:
        shapes = "  ".join(f"{name}={tensor.shape}" for name, tensor in tensors.items())
        msg = f"Incorrect shapes. The shapes of all the input tensors must be equal: {shapes}"
        raise ValueError(msg)


def validate_sequence_size(size: Size) -> None:
    r"""Check if a size has a batch and a sequence dimension.

    Args:
        size: The shape ``(batch_size, seq_len, *)`` of a batch of
            sequences.

    Raises:
        ValueError: if ``size`` has less than 2 dimensions.

    Example usage:

    ```pycon

    >>> from startorch.utils.validation import validate_sequence_size
    >>> validate_sequence_size((4, 12))

    ```
    """
    if len(size) < 2:
        msg = (
            "The size of a batch of sequences has to have at least 2 dimensions "
            f"(batch_size, seq_len, *) but received {tuple(size)}"
        )
        raise ValueError(msg)
