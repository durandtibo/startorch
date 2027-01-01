r"""Contain the functions shared by the operations."""

from __future__ import annotations

__all__ = [
    "check_categories",
    "check_feature_size",
    "check_kind",
    "check_value_and_mask",
    "validate_has_dimension",
]

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from startorch.core.op import Op
    from startorch.core.var import Kind, Var


def validate_has_dimension(inputs: torch.Tensor) -> None:
    r"""Check that a tensor of features has a last dimension.

    Args:
        inputs: The tensor.

    Raises:
        ValueError: if the tensor is a scalar.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops.utils import validate_has_dimension
    >>> validate_has_dimension(torch.ones(2))

    ```
    """
    if inputs.ndim == 0:
        msg = "`inputs` has to have at least 1 dimension (received a scalar)"
        raise ValueError(msg)


def check_categories(var: Var, num_categories: int) -> None:
    r"""Check that the categories of integer values are among the ones
    that an operation supports.

    Args:
        var: The description of the input. Integers without a known number
            of categories are only checked at application.
        num_categories: The number of categories that the operation
            supports.

    Raises:
        ValueError: if the input has more categories.

    Example usage:

    ```pycon

    >>> from startorch.core import Var
    >>> from startorch.ops.utils import check_categories
    >>> check_categories(Var("int", categories=3), 4)

    ```
    """
    if var.categories is not None and var.categories > num_categories:
        msg = f"`inputs` can have at most {num_categories} categories (received {var.categories})"
        raise ValueError(msg)


def check_kind(op: Op, var: Var, supported: Sequence[Kind]) -> None:
    r"""Check that an operation supports the kind of an input.

    Args:
        op: The operation.
        var: The description of the input.
        supported: The supported kinds.

    Raises:
        TypeError: if the kind is not supported.

    Example usage:

    ```pycon

    >>> from startorch.core import Var
    >>> from startorch.ops import Abs
    >>> from startorch.ops.utils import check_kind
    >>> check_kind(Abs(), Var("int"), ("float", "int"))

    ```
    """
    if var.kind not in supported:
        msg = (
            f"{type(op).__qualname__} does not support values of kind {var.kind!r} "
            f"(supported: {', '.join(map(repr, supported))})"
        )
        raise TypeError(msg)


def check_feature_size(var: Var, size: int) -> None:
    r"""Check the length of the last event dimension.

    Args:
        var: The description of the input.
        size: The expected length.

    Raises:
        ValueError: if the last dimension is not ``size``.

    Example usage:

    ```pycon

    >>> from startorch.core import Var
    >>> from startorch.ops.utils import check_feature_size
    >>> check_feature_size(Var("float", (3,)), 3)

    ```
    """
    if var.shape[-1:] != (size,):
        msg = f"`inputs` has to have {size} features (received the event shape {var.shape})"
        raise ValueError(msg)


def check_value_and_mask(op: Op, num_inputs: int) -> None:
    r"""Check the number of inputs of an operation that takes values and
    an optional padding mask.

    Args:
        op: The operation.
        num_inputs: The number of inputs.

    Raises:
        ValueError: if there is not one or two inputs.

    Example usage:

    ```pycon

    >>> from startorch.ops import Sort
    >>> from startorch.ops.utils import check_value_and_mask
    >>> check_value_and_mask(Sort(), 2)

    ```
    """
    if num_inputs not in (1, 2):
        msg = (
            f"{type(op).__qualname__} takes the values and optionally the padding mask "
            f"(received {num_inputs} inputs)"
        )
        raise ValueError(msg)
