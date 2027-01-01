r"""Contain the operations that read a table."""

from __future__ import annotations

__all__ = ["Lookup", "Lut"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.op import Op
from startorch.core.var import Var, kind_of
from startorch.ops.utils import check_categories, check_feature_size, validate_has_dimension
from startorch.utils.tensor import to_data_tensor
from startorch.utils.validation import validate_all_finite, validate_ndim

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.stream import Stream


class Lookup(Op):
    r"""Implement the operation that reads the row of a table for each
    state.

    The inputs of shape ``(*size, 1)`` are integer states, and the
    values of shape ``(*size, out_size)`` are the rows of the table.
    The values have the data type of the table.

    Args:
        table: The table, of shape ``(num_states, out_size)``: a tensor
            or nested lists.

    Raises:
        ValueError: if ``table`` is not a finite matrix, or the states
            of a model have more categories than it has rows. At
            application, if the last dimension of the inputs is not 1
            or a state is not in ``[0, num_states)``.
        TypeError: at application, if the states are not integers.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Lookup
    >>> op = Lookup([[0.0, 1.0], [2.0, 3.0]])
    >>> op.apply(torch.tensor([[1], [0]]))
    tensor([[2., 3.],
            [0., 1.]])

    ```
    """

    min_event_ndim: ClassVar[int] = 1

    def __init__(self, table: torch.Tensor | Sequence[Sequence[float]]) -> None:
        super().__init__()
        self._table = to_data_tensor(table).clone()
        validate_ndim(self._table, 2, "table")
        validate_all_finite(self._table, "table")

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (states,) = inputs
        validate_has_dimension(states)
        if states.is_floating_point() or states.is_complex() or states.dtype == torch.bool:
            msg = f"The states have to be integers (received {states.dtype})"
            raise TypeError(msg)
        if states.shape[-1] != 1:
            msg = f"The last dimension of `inputs` has to be 1 (received {tuple(states.shape)})"
            raise ValueError(msg)
        num_states = self._table.shape[0]
        if torch.any((states < 0) | (states >= num_states)):
            msg = f"All the states have to be in [0, {num_states})"
            raise ValueError(msg)
        return self._table.to(states.device)[states.squeeze(-1).long()].clone()

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        if var.kind != "int":
            msg = f"The states have to be integers (received the kind {var.kind!r})"
            raise TypeError(msg)
        check_feature_size(var, 1)
        check_categories(var, self._table.shape[0])
        return Var(kind_of(self._table.dtype), (*var.shape[:-1], self._table.shape[1]))


class Lut(Op):
    r"""Implement a operation that reads values in a lookup
    table.

    The input contains the indices, and the output the values of the
    table at these indices.

    Args:
        weights: The lookup table.

    Raises:
        ValueError: if ``weights`` is a scalar, the indices of a model
            have more categories than it has values, or at application
            if an index is not in ``[0, len(weights))``.
        TypeError: at application, if the indices are not integers.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Lut
    >>> op = Lut([5.0, 4.0, 3.0])
    >>> op.apply(torch.tensor([2, 0]))
    tensor([3., 5.])

    ```
    """

    def __init__(self, weights: torch.Tensor | Sequence[float]) -> None:
        super().__init__()
        self._weights = to_data_tensor(weights).clone()
        if self._weights.ndim == 0:
            msg = "`weights` has to be a tensor with at least 1 dimension (received a scalar)"
            raise ValueError(msg)

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (indices,) = inputs
        if indices.dtype == torch.bool or indices.is_floating_point() or indices.is_complex():
            msg = f"The indices have to be integers (received {indices.dtype})"
            raise TypeError(msg)
        num_values = self._weights.shape[0]
        if torch.any((indices < 0) | (indices >= num_values)):
            msg = f"All the indices have to be in [0, {num_values})"
            raise ValueError(msg)
        # A 0-d index gives a view of the table, so the result is copied.
        return self._weights.to(indices.device)[indices.long()].clone()

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        if var.kind != "int":
            msg = f"The indices have to be integers (received the kind {var.kind!r})"
            raise TypeError(msg)
        check_categories(var, self._weights.shape[0])
        return Var(kind_of(self._weights.dtype), (*var.shape, *self._weights.shape[1:]))
