r"""Contain the functions shared by the operations."""

from __future__ import annotations

__all__ = ["validate_has_dimension"]

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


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
