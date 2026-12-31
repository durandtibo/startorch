r"""Contain the mechanism that reads a table."""

from __future__ import annotations

__all__ = ["Lookup"]

from typing import TYPE_CHECKING

import torch
from typing_extensions import override

from startorch.mechanism.base import Mechanism
from startorch.utils.tensor import to_data_tensor
from startorch.utils.validation import validate_all_finite, validate_ndim

if TYPE_CHECKING:
    from collections.abc import Sequence


class Lookup(Mechanism):
    r"""Implement the mechanism that reads the row of a table for each
    state.

    The inputs of shape ``(*size, 1)`` are integer states, and the
    values of shape ``(*size, out_size)`` are the rows of the table.
    The values have the data type of the table.

    Args:
        table: The table, of shape ``(num_states, out_size)``: a tensor
            or nested lists.

    Raises:
        ValueError: if ``table`` is not a finite matrix. At
            application, if the last dimension of the inputs is not 1
            or a state is not in ``[0, num_states)``.
        TypeError: at application, if the states are not integers.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.mechanism import Lookup
    >>> mechanism = Lookup([[0.0, 1.0], [2.0, 3.0]])
    >>> mechanism.apply(torch.tensor([[1], [0]]))
    tensor([[2., 3.],
            [0., 1.]])

    ```
    """

    def __init__(self, table: torch.Tensor | Sequence[Sequence[float]]) -> None:
        super().__init__()
        self._table = to_data_tensor(table).clone()
        validate_ndim(self._table, 2, "table")
        validate_all_finite(self._table, "table")

    @override
    def _apply(self, inputs: torch.Tensor, *, rng: torch.Generator | None) -> torch.Tensor:
        if inputs.is_floating_point() or inputs.is_complex() or inputs.dtype == torch.bool:
            msg = f"The states have to be integers (received {inputs.dtype})"
            raise TypeError(msg)
        if inputs.shape[-1] != 1:
            msg = f"The last dimension of `inputs` has to be 1 (received {tuple(inputs.shape)})"
            raise ValueError(msg)
        num_states = self._table.shape[0]
        if torch.any((inputs < 0) | (inputs >= num_states)):
            msg = f"All the states have to be in [0, {num_states})"
            raise ValueError(msg)
        return self._table.to(inputs.device)[inputs.squeeze(-1).long()].clone()
