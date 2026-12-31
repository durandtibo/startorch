r"""Contain the operations on matrices."""

from __future__ import annotations

from coola.validation import (
    validate_ge,
    validate_gt,
    validate_int,
    validate_number,
    validate_range,
)

__all__ = ["MaskSquare", "Normalize"]


from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from torch.nn import functional
from typing_extensions import override

from startorch.core.op import Op
from startorch.core.stream import Stream
from startorch.utils.number import to_python_number

if TYPE_CHECKING:
    from startorch.core.field import Field
    from startorch.core.var import Var


class Normalize(Op):
    r"""Implement a operation that normalizes the vectors of a
    dimension.

    With ``p=1`` a matrix of positive values becomes a transition
    matrix.

    Args:
        p: The exponent of the norm.
        dim: The dimension to normalize.

    Raises:
        TypeError: if ``p`` is not a number or ``dim`` is not an
            integer, or at application if the tensor is not a
            floating or complex tensor.
        ValueError: if ``p`` is not greater than 0, or at
            transformation if the tensor has no dimension ``dim``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Normalize
    >>> op = Normalize()
    >>> op.apply(torch.tensor([[1.0, 3.0], [2.0, 2.0]]))
    tensor([[0.2500, 0.7500],
            [0.5000, 0.5000]])

    ```
    """

    min_event_ndim: ClassVar[int] = 1

    def __init__(self, *, p: float = 1.0, dim: int = -1) -> None:
        super().__init__()
        validate_number(p, name="p")
        validate_gt(p, 0, name="p")
        validate_int(dim, name="dim")
        self._p = to_python_number(p)
        self._dim = dim

    @override
    def infer_var(self, *variables: Var) -> Any:
        output = super().infer_var(*variables)
        ndim = len(variables[0].shape)
        # the dimension 0 of the values is the one of the examples
        if not (-ndim <= self._dim < 0 or 1 <= self._dim <= ndim):
            msg = f"`dim` has to be an event dimension (received {self._dim})"
            raise ValueError(msg)
        return output

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (tensor,) = inputs
        if not (tensor.is_floating_point() or tensor.is_complex()):
            msg = f"Expected a floating tensor but received {tensor.dtype}"
            raise TypeError(msg)
        validate_range(self._dim, -tensor.ndim, tensor.ndim - 1, name="dim")
        return functional.normalize(tensor, p=self._p, dim=self._dim)

    @override
    def _infer(self, *fields: Field) -> Field:
        (field,) = fields
        if field.kind not in (None, "float"):
            msg = f"`inputs` has to be floating (received the kind {field.kind!r})"
            raise TypeError(msg)
        return replace(field, kind="float")


class MaskSquare(Op):
    r"""Implement a operation that sets to 0 some values of each
    row and column of square matrices.

    The input has the shape ``(*, n, n)``. Each matrix has its own mask.

    Args:
        num_mask: The number of values to mask in each row and column.

    Raises:
        TypeError: if ``num_mask`` is not an integer.
        ValueError: if ``num_mask`` is negative, or at application if
            the input is not a batch of square matrices or ``num_mask``
            is greater than ``n``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import MaskSquare
    >>> op = MaskSquare(num_mask=3)
    >>> op
    MaskSquare(num_mask=3)
    >>> out = op.apply(torch.ones(2, 4, 4))
    >>> out.sum(dim=-1)
    tensor([[1., 1., 1., 1.],
            [1., 1., 1., 1.]])

    ```
    """

    min_event_ndim: ClassVar[int] = 2

    def __init__(self, num_mask: int) -> None:
        super().__init__()
        validate_int(num_mask, name="num_mask")
        validate_ge(num_mask, 0, name="num_mask")
        self._num_mask = num_mask

    @override
    def infer_var(self, *variables: Var) -> Any:
        output = super().infer_var(*variables)
        shape = variables[0].shape
        if shape[-1] != shape[-2] or self._num_mask > shape[-1]:
            msg = (
                f"MaskSquare needs square matrices of at least {self._num_mask} rows "
                f"(received the event shape {shape})"
            )
            raise ValueError(msg)
        return output

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (tensor,) = inputs
        return _mask_square_matrices(tensor, num_mask=self._num_mask, rng=stream)

    @override
    def _infer(self, *fields: Field) -> Field:
        return fields[0]


def _mask_square_matrices(
    matrices: torch.Tensor,
    num_mask: int,
    *,
    rng: torch.Generator | Stream | int | None = None,
) -> torch.Tensor:
    r"""Set to 0 the same number of values in each row and column of
    square matrices.

    The mask of each matrix is a band of a circulant matrix whose rows
    and columns are shuffled.

    Args:
        matrices: The matrices, of shape ``(*, n, n)``.
        num_mask: The number of values to mask in each row and column.
        rng: The source of randomness, see ``Stream.from_rng``.

    Returns:
        A new tensor with the masked values.

    Raises:
        ValueError: if the input is not a batch of square matrices or
            ``num_mask`` is greater than ``n``.
    """
    if matrices.ndim < 2 or matrices.shape[-1] != matrices.shape[-2]:
        msg = f"Expected a tensor of shape (*, n, n) but received {tuple(matrices.shape)}"
        raise ValueError(msg)
    size = matrices.shape[-1]
    if num_mask > size:
        msg = f"Incorrect number of values to mask: {num_mask}"
        raise ValueError(msg)
    stream = Stream.from_rng(rng)
    device = matrices.device
    indices = torch.arange(size, device=device)
    band = (indices.unsqueeze(1) - indices) % max(size, 1) < num_mask
    rows, columns = (
        torch.rand(
            matrices.shape[:-1], generator=stream.child(name).torch(device), device=device
        ).argsort(dim=-1)
        for name in ("rows", "columns")
    )
    mask = band[rows.unsqueeze(-1), columns.unsqueeze(-2)]
    return matrices.masked_fill(mask, 0)
