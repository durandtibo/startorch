r"""Contain the functions shared by the operations."""

from __future__ import annotations

__all__ = [
    "check_feature_size",
    "check_value_and_mask",
    "combine_fields",
    "keep_time",
    "validate_has_dimension",
]

from typing import TYPE_CHECKING

from startorch.core.field import Field, merge_fields

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch

    from startorch.core.op import Op


def validate_has_dimension(inputs: torch.Tensor) -> None:
    r"""Check that a tensor of features has a last dimension.

    Args:
        inputs: The tensor.

    Raises:
        ValueError: if the tensor is a scalar.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op.utils import validate_has_dimension
    >>> validate_has_dimension(torch.ones(2))

    ```
    """
    if inputs.ndim == 0:
        msg = "`inputs` has to have at least 1 dimension (received a scalar)"
        raise ValueError(msg)


def check_feature_size(field: Field, size: int) -> None:
    r"""Check the length of the last feature dimension, when it is known.

    Args:
        field: The description of the input.
        size: The expected length.

    Raises:
        ValueError: if the last dimension is known and is not ``size``.

    Example usage:

    ```pycon

    >>> from startorch.core import Field
    >>> from startorch.op.utils import check_feature_size
    >>> check_feature_size(Field("float", (3,)), 3)

    ```
    """
    if field.shape and field.shape[-1] not in (None, size):
        msg = f"`inputs` has to have {size} features (received the feature shape {field.shape})"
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

    >>> from startorch.op import Sort
    >>> from startorch.op.utils import check_value_and_mask
    >>> check_value_and_mask(Sort(), 2)

    ```
    """
    if num_inputs not in (1, 2):
        msg = (
            f"{type(op).__qualname__} takes the values and optionally the padding mask "
            f"(received {num_inputs} inputs)"
        )
        raise ValueError(msg)


def keep_time(field: Field) -> bool | None:
    r"""Get the time axis of the output of an operation over the last
    dimension.

    The last dimension of an input without feature dimension can be the
    time, so nothing is known.

    Args:
        field: The description of the input.

    Returns:
        The ``time`` of the input if it has feature dimensions,
            otherwise ``None``.

    Example usage:

    ```pycon

    >>> from startorch.core import Field
    >>> from startorch.op.utils import keep_time
    >>> keep_time(Field("float", (3,), time=True))
    True

    ```
    """
    return field.time if field.shape else None


def combine_fields(fields: Sequence[Field]) -> Field:
    r"""Describe the output of an elementwise operation on several
    inputs.

    Args:
        fields: The description of each input.

    Returns:
        The description: the floating kind wins, then the integer one,
            and the shape and the time are known if they are the same.

    Example usage:

    ```pycon

    >>> from startorch.core import Field
    >>> from startorch.op.utils import combine_fields
    >>> combine_fields([Field("int", ()), Field("float", ())])
    Field(kind='float', shape=(), time=None)

    ```
    """
    kinds = {field.kind for field in fields}
    if "float" in kinds:
        kind = "float"
    elif None in kinds:
        kind = None
    else:
        kind = "int" if "int" in kinds else "bool"
    merged = merge_fields(fields)
    return Field(kind, merged.shape, merged.time)
