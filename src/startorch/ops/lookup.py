r"""Contain the operations that read a table."""

from __future__ import annotations

__all__ = ["Lookup", "Lut", "ReadRow", "TakeRows"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_isinstance
from typing_extensions import override

from startorch.core.op import Op
from startorch.core.var import Var, kind_of
from startorch.ops.utils import check_categories, check_feature_size, validate_has_dimension
from startorch.utils.tensor import to_data_tensor
from startorch.utils.validation import validate_all_finite, validate_ndim

if TYPE_CHECKING:
    from collections.abc import Sequence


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
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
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
    r"""Implement an operation that reads values in a lookup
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
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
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


class TakeRows(Op):
    r"""Implement the operation that reads the rows of the table of each
    example, such as the rows that foreign keys point to.

    The first input contains the keys, of shape
    ``(num_examples, length)``, whose second dimension is the axis of
    the operation. The second input is the table of each example, of
    shape ``(num_examples, num_rows, *feature)``, which does not have
    this axis. The values have the shape
    ``(num_examples, length, *feature)``.

    Args:
        axis: The name of the axis of the keys, in a graph of variables.

    Raises:
        TypeError: if ``axis`` is not a string, if the keys of a model
            are not integers, or at application if they are not.
        ValueError: if the keys of a model are not scalars or have more
            categories than the table has rows, or the table has no row
            dimension. At application, if a key is not in
            ``[0, num_rows)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import TakeRows
    >>> table = torch.tensor([[[0.0], [1.0]], [[2.0], [3.0]]])
    >>> TakeRows().apply(torch.tensor([[1, 0, 1], [0, 0, 1]]), table)
    tensor([[[1.],
             [0.],
             [1.]],
    <BLANKLINE>
            [[2.],
             [2.],
             [3.]]])

    ```
    """

    num_inputs: ClassVar[int | None] = 2
    static_inputs: ClassVar[tuple[int, ...]] = (1,)

    def __init__(self, *, axis: str = "time") -> None:
        super().__init__()
        validate_isinstance(axis, str, name="axis")
        self._axis = axis

    @property
    @override
    def axis(self) -> str | None:
        return self._axis

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        keys, table = inputs
        if keys.dtype == torch.bool or keys.is_floating_point() or keys.is_complex():
            msg = f"The keys have to be integers (received {keys.dtype})"
            raise TypeError(msg)
        num_rows = table.shape[1]
        if torch.any((keys < 0) | (keys >= num_rows)):
            msg = f"All the keys have to be in [0, {num_rows})"
            raise ValueError(msg)
        examples = torch.arange(len(keys), device=keys.device).unsqueeze(1)
        return table.to(keys.device)[examples, keys.long()]

    @override
    def infer(self, *variables: Var) -> Var:
        keys, table = variables
        if keys.kind != "int":
            msg = f"The keys have to be integers (received the kind {keys.kind!r})"
            raise TypeError(msg)
        if keys.shape:
            msg = f"The keys have to be scalars (received the event shape {keys.shape})"
            raise ValueError(msg)
        if not table.shape:
            msg = "The table has to have a dimension of rows (received a scalar)"
            raise ValueError(msg)
        check_categories(keys, table.shape[0])
        return Var(table.kind, table.shape[1:], categories=table.categories)


class ReadRow(Op):
    r"""Implement the operation that reads a row of the table of each
    example.

    The inputs are the index of the row, a scalar, and the table, of
    event shape ``(num_rows, *shape)``, such as a shared value. The
    output has the event shape ``shape``.

    Raises:
        TypeError: at construction of an expression, if the indices are
            not integers.
        ValueError: at construction of an expression, if the index is not
            a scalar or the table has no dimension of rows, or at
            application if an index is not a row of the table.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import ReadRow
    >>> ReadRow().apply(torch.tensor([1, 0]), torch.tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]]))
    tensor([[3, 4],
            [5, 6]])

    ```
    """

    num_inputs: ClassVar[int | None] = 2

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        indices, table = inputs
        num_rows = table.shape[1]
        if torch.any((indices < 0) | (indices >= num_rows)):
            msg = f"All the indices have to be in [0, {num_rows})"
            raise ValueError(msg)
        examples = torch.arange(len(indices), device=indices.device)
        return table.to(indices.device)[examples, indices.long()]

    @override
    def infer(self, *variables: Var) -> Var:
        indices, table = variables
        if indices.kind != "int":
            msg = f"The indices have to be integers (received the kind {indices.kind!r})"
            raise TypeError(msg)
        if indices.shape:
            msg = f"The indices have to be scalars (received the event shape {indices.shape})"
            raise ValueError(msg)
        if not table.shape:
            msg = "The table has to have a dimension of rows (received a scalar)"
            raise ValueError(msg)
        check_categories(indices, table.shape[0])
        return Var(table.kind, table.shape[1:], categories=table.categories)
