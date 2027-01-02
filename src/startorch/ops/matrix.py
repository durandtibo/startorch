r"""Contain the operations on matrices."""

from __future__ import annotations

from coola.validation import (
    validate_ge,
    validate_gt,
    validate_int,
    validate_number,
    validate_range,
)

__all__ = ["MaskSquare", "Normalize", "Softmax"]


from typing import ClassVar

import torch
from torch.nn import functional
from typing_extensions import override

from startorch.core.op import Op
from startorch.core.var import Var
from startorch.utils.number import to_python_number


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
    >>> from startorch.ops import Normalize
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
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (tensor,) = inputs
        if not (tensor.is_floating_point() or tensor.is_complex()):
            msg = f"Expected a floating tensor but received {tensor.dtype}"
            raise TypeError(msg)
        validate_range(self._dim, -tensor.ndim, tensor.ndim - 1, name="dim")
        return functional.normalize(tensor, p=self._p, dim=self._dim)

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        if var.kind != "float":
            msg = f"`inputs` has to be floating (received the kind {var.kind!r})"
            raise TypeError(msg)
        ndim = len(var.shape)
        # the dimension 0 of the values is the one of the examples
        if not (-ndim <= self._dim < 0 or 1 <= self._dim <= ndim):
            msg = f"`dim` has to be an event dimension (received {self._dim})"
            raise ValueError(msg)
        return Var("float", var.shape)


class MaskSquare(Op):
    r"""Implement a operation that sets to 0 some values of each row and
    column of square matrices.

    The inputs are the matrices, of shape ``(*, n, n)``, and two tensors
    of uniform values of shape ``(*, n)``, which shuffle the rows and the
    columns of the mask. Each matrix has its own mask, a band of a
    circulant matrix whose rows and columns are shuffled.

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
    >>> from startorch.ops import MaskSquare
    >>> op = MaskSquare(num_mask=3)
    >>> op
    MaskSquare(num_mask=3)
    >>> out = op.apply(torch.ones(2, 4, 4), torch.rand(2, 4), torch.rand(2, 4))
    >>> out.sum(dim=-1)
    tensor([[1., 1., 1., 1.],
            [1., 1., 1., 1.]])

    ```
    """

    num_inputs: ClassVar[int | None] = 3
    min_event_ndim: ClassVar[int] = 2

    def __init__(self, num_mask: int) -> None:
        super().__init__()
        validate_int(num_mask, name="num_mask")
        validate_ge(num_mask, 0, name="num_mask")
        self._num_mask = num_mask

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        matrices, rows, columns = inputs
        if matrices.ndim < 2 or matrices.shape[-1] != matrices.shape[-2]:
            msg = f"Expected a tensor of shape (*, n, n) but received {tuple(matrices.shape)}"
            raise ValueError(msg)
        size = matrices.shape[-1]
        if self._num_mask > size:
            msg = f"Incorrect number of values to mask: {self._num_mask}"
            raise ValueError(msg)
        indices = torch.arange(size, device=matrices.device)
        band = (indices.unsqueeze(1) - indices) % max(size, 1) < self._num_mask
        rows, columns = rows.argsort(dim=-1), columns.argsort(dim=-1)
        mask = band[rows.unsqueeze(-1), columns.unsqueeze(-2)]
        return matrices.masked_fill(mask, 0)

    @override
    def infer(self, *variables: Var) -> Var:
        var = variables[0]
        shape = var.shape
        if shape[-1] != shape[-2] or self._num_mask > shape[-1]:
            msg = (
                f"MaskSquare needs square matrices of at least {self._num_mask} rows "
                f"(received the event shape {shape})"
            )
            raise ValueError(msg)
        return Var(var.kind, shape)


class Softmax(Op):
    r"""Implement the softmax over the last event dimension: the
    probabilities proportional to ``exp(inputs)``.

    Raises:
        TypeError: at construction of an expression, if the inputs are
            not floating.
        ValueError: at construction of an expression, if the inputs are
            scalars.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Softmax
    >>> Softmax().apply(torch.tensor([[0.0, 0.0]]))
    tensor([[0.5000, 0.5000]])

    ```
    """

    min_event_ndim: ClassVar[int] = 1

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (tensor,) = inputs
        return tensor.softmax(dim=-1)

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        if var.kind != "float":
            msg = f"`inputs` has to be floating (received the kind {var.kind!r})"
            raise TypeError(msg)
        if not var.shape:
            msg = "`inputs` has to have an event dimension (received a scalar)"
            raise ValueError(msg)
        return Var("float", var.shape)
