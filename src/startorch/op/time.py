r"""Contain the operations along the time axis, the second dimension of
``(batch, seq, *feature)``."""

from __future__ import annotations

__all__ = ["Cumsum", "Sort"]

from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_isinstance
from typing_extensions import override

from startorch.core.field import add_time, as_field
from startorch.core.op import Op
from startorch.op.utils import check_value_and_mask
from startorch.utils.mask import find_real_steps

if TYPE_CHECKING:
    from startorch.core.field import Field
    from startorch.core.stream import Stream
    from startorch.core.var import Var


class Cumsum(Op):
    r"""Implement the operation that computes the cumulative sum over time.

    The input has the shape ``(batch, seq, *feature)``.

    Raises:
        ValueError: at application, if the input has less than 2
            dimensions.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Cumsum
    >>> Cumsum().apply(torch.ones(2, 4))
    tensor([[1., 2., 3., 4.],
            [1., 2., 3., 4.]])

    ```
    """

    @property
    @override
    def over_time(self) -> bool:
        return True

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (value,) = inputs
        _validate_time_axis(value)
        return value.cumsum(dim=1)

    @override
    def _infer(self, *fields: Field) -> Field:
        (field,) = fields
        # the sum of booleans counts them
        kind = "int" if field.kind == "bool" else field.kind
        return as_field(add_time(replace(field, kind=kind), "Cumsum"))


class Sort(Op):
    r"""Implement the operation that sorts the values over time.

    The inputs are the values, of shape ``(batch, seq, *feature)``, and
    optionally the padding mask of shape ``(batch, seq)``: only the real
    steps are then sorted, and the padded steps keep their values. Each
    feature is sorted on its own.

    Args:
        descending: If ``True``, the values are sorted in descending
            order.

    Raises:
        TypeError: if ``descending`` is not a ``bool``.
        ValueError: at application, if the values have less than 2
            dimensions.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Sort
    >>> Sort().apply(torch.tensor([[3, 1, 2]]))
    tensor([[1, 2, 3]])

    ```
    """

    takes_mask: ClassVar[bool] = True

    num_inputs: ClassVar[int | None] = None

    def __init__(self, *, descending: bool = False) -> None:
        super().__init__()
        validate_isinstance(descending, bool, name="descending")
        self._descending = descending

    @property
    @override
    def over_time(self) -> bool:
        return True

    @override
    def check_num_inputs(self, num_inputs: int) -> None:
        check_value_and_mask(self, num_inputs)

    @override
    def infer_categories(self, *variables: Var) -> int | None:
        return variables[0].categories

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        value = inputs[0]
        _validate_time_axis(value)
        real = find_real_steps(inputs[1], value, "value") if len(inputs) > 1 else None
        values, order = value.sort(dim=1, descending=self._descending)
        if real is None:
            return values
        real = real.expand_as(value)
        # a stable sort moves the padded values after the real ones and keeps their order
        padded = (~real.gather(1, order)).long()
        order = order.gather(1, padded.argsort(dim=1, stable=True))
        return torch.where(real, value.gather(1, order), value)

    @override
    def _infer(self, *fields: Field) -> Field:
        return as_field(add_time(fields[0], "Sort"))


def _validate_time_axis(value: torch.Tensor) -> None:
    r"""Check that values have a time axis.

    Args:
        value: The values.

    Raises:
        ValueError: if the values have less than 2 dimensions.
    """
    if value.ndim < 2:
        msg = (
            f"The values have to have the shape (batch, seq, *feature) "
            f"(received {tuple(value.shape)})"
        )
        raise ValueError(msg)
