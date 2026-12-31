r"""Contain the operations that select, combine and compare tensors."""

from __future__ import annotations

__all__ = ["Atan", "Concat", "LessEqual", "Ndtr", "Select", "Stack", "Sum", "Where"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_int
from typing_extensions import override

from startorch.core.field import Field
from startorch.core.op import Op

if TYPE_CHECKING:
    from startorch.core.stream import Stream
    from startorch.core.var import Kind, Var


class Atan(Op):
    r"""Implement the arctangent.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Atan
    >>> Atan().apply(torch.tensor([0.0]))
    tensor([0.])

    ```
    """

    num_inputs = 1

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return inputs[0].atan()

    @override
    def _infer(self, *fields: Field) -> Field:
        return Field("float", fields[0].shape, fields[0].time)


class Concat(Op):
    r"""Implement the concatenation of tensors along their last dimension.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Concat
    >>> Concat().apply(torch.tensor([[1, 2]]), torch.tensor([[3]]))
    tensor([[1, 2, 3]])

    ```
    """

    num_inputs = None
    min_event_ndim = 1

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return torch.cat(inputs, dim=-1)

    @override
    def _infer(self, *fields: Field) -> Field:
        kind = _common_kind(fields)
        shapes = [shape for field in fields if (shape := _known_shape(field)) is not None]
        if len(shapes) != len(fields):
            return Field(kind, time=fields[0].time)
        if len({shape[:-1] for shape in shapes}) > 1:
            msg = f"The inputs can only differ in their last dimension (received {shapes})"
            raise ValueError(msg)
        shape = (*shapes[0][:-1], sum(shape[-1] for shape in shapes))
        return Field(kind, shape, fields[0].time)


class LessEqual(Op):
    r"""Implement the comparison ``first <= second``, with the values 0
    and 1.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import LessEqual
    >>> LessEqual().apply(torch.tensor([1.0, 3.0]), torch.tensor([2.0, 2.0]))
    tensor([1, 0])

    ```
    """

    num_inputs = 2

    @override
    def infer_categories(self, *variables: object) -> int:
        return 2

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        first, second = inputs
        return (first <= second).long()

    @override
    def _infer(self, *fields: Field) -> Field:
        first, second = map(_known_shape, fields)
        if first is None or second is None:
            return Field("int", time=fields[0].time)
        return Field("int", tuple(torch.broadcast_shapes(first, second)), fields[0].time)


class Ndtr(Op):
    r"""Implement the cumulative distribution function of the standard
    Normal law.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Ndtr
    >>> Ndtr().apply(torch.tensor([0.0]))
    tensor([0.5000])

    ```
    """

    num_inputs = 1

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return torch.special.ndtr(inputs[0])

    @override
    def _infer(self, *fields: Field) -> Field:
        return Field("float", fields[0].shape, fields[0].time)


class Select(Op):
    r"""Implement the selection of one element of the last dimension.

    Args:
        index: The index of the element, non-negative.

    Raises:
        TypeError: if ``index`` is not an integer.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Select
    >>> Select(1).apply(torch.tensor([[1, 2], [3, 4]]))
    tensor([2, 4])

    ```
    """

    num_inputs = 1
    min_event_ndim = 1

    def __init__(self, index: int) -> None:
        super().__init__()
        validate_int(index, name="index")
        self._index = int(index)

    @override
    def infer_categories(self, *variables: Var) -> int | None:
        return variables[0].categories

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return inputs[0].select(-1, self._index).clone()

    @override
    def _infer(self, *fields: Field) -> Field:
        (field,) = fields
        shape = _known_shape(field)
        if shape is None:
            return Field(field.kind, time=field.time)
        if not 0 <= self._index < shape[-1]:
            msg = f"`index` has to be in [0, {shape[-1]}) (received {self._index})"
            raise ValueError(msg)
        return Field(field.kind, shape[:-1], field.time)


class Stack(Op):
    r"""Implement the stack of tensors of the same shape along a new last
    dimension.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Stack
    >>> Stack().apply(torch.tensor([1, 2]), torch.tensor([3, 4]))
    tensor([[1, 3],
            [2, 4]])

    ```
    """

    num_inputs = None

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return torch.stack(inputs, dim=-1)

    @override
    def _infer(self, *fields: Field) -> Field:
        kind = _common_kind(fields)
        shapes = [shape for field in fields if (shape := _known_shape(field)) is not None]
        if len(shapes) != len(fields):
            return Field(kind, time=fields[0].time)
        if len(set(shapes)) > 1:
            msg = f"The inputs have to have the same shape (received {shapes})"
            raise ValueError(msg)
        return Field(kind, (*shapes[0], len(fields)), fields[0].time)


class Sum(Op):
    r"""Implement the sum over the last dimension.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Sum
    >>> Sum().apply(torch.tensor([[1, 2], [3, 4]]))
    tensor([3, 7])

    ```
    """

    num_inputs = 1
    min_event_ndim = 1

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return inputs[0].sum(dim=-1)

    @override
    def _infer(self, *fields: Field) -> Field:
        (field,) = fields
        kind = "int" if field.kind == "bool" else field.kind
        shape = _known_shape(field)
        return Field(kind, None if shape is None else shape[:-1], field.time)


class Where(Op):
    r"""Implement the choice ``first`` where ``condition`` is not zero,
    else ``second``.

    The shape of ``condition`` is the start of the shape of the values.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Where
    >>> Where().apply(torch.tensor([1, 0]), torch.zeros(2, 2), torch.ones(2, 2))
    tensor([[0., 0.],
            [1., 1.]])

    ```
    """

    num_inputs = 3

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        condition, first, second = inputs
        ndim = max(first.ndim, second.ndim)
        condition = condition.view(*condition.shape, *[1] * (ndim - condition.ndim))
        return torch.where(condition != 0, first, second)

    @override
    def _infer(self, *fields: Field) -> Field:
        condition, first, second = fields
        kind = _common_kind((first, second))
        condition_shape, first_shape, second_shape = map(_known_shape, fields)
        if condition_shape is None or first_shape is None or second_shape is None:
            return Field(kind, time=first.time)
        shape = tuple(torch.broadcast_shapes(first_shape, second_shape))
        if shape[: len(condition_shape)] != condition_shape:
            msg = (
                f"The shape of the condition {condition.shape} has to be the start of the shape "
                f"of the values {shape}"
            )
            raise ValueError(msg)
        return Field(kind, shape, first.time)


def _known_shape(field: Field) -> tuple[int, ...] | None:
    r"""Get the shape of a field if all its dimensions are known.

    Args:
        field: The field.

    Returns:
        The shape, or ``None``.
    """
    if field.shape is None:
        return None
    shape = tuple(size for size in field.shape if size is not None)
    return shape if len(shape) == len(field.shape) else None


def _common_kind(fields: tuple[Field, ...]) -> Kind | None:
    r"""Get the kind of values that combine several fields.

    Args:
        fields: The fields, at least one.

    Returns:
        Their kind if it is the same, else ``'float'``.
    """
    kinds = {field.kind for field in fields}
    return kinds.pop() if len(kinds) == 1 else "float"
