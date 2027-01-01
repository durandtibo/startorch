r"""Contain the operations that select, combine and compare tensors."""

from __future__ import annotations

__all__ = ["Atan", "Concat", "LessEqual", "Ndtr", "Select", "Stack", "Sum", "Where"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_int
from typing_extensions import override

from startorch.core.arithmetic import BroadcastOp
from startorch.core.op import Op
from startorch.core.var import Var, combine_kinds
from startorch.utils.tensor import insert_dims

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.stream import Stream


class Atan(Op):
    r"""Implement the arctangent.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Atan
    >>> Atan().apply(torch.tensor([0.0]))
    tensor([0.])

    ```
    """

    num_inputs = 1

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return inputs[0].atan()

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("float", variables[0].shape)


class Concat(Op):
    r"""Implement the concatenation of tensors along their last dimension.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Concat
    >>> Concat().apply(torch.tensor([[1, 2]]), torch.tensor([[3]]))
    tensor([[1, 2, 3]])

    ```
    """

    num_inputs = None
    min_event_ndim = 1

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return torch.cat(inputs, dim=-1)

    @override
    def infer(self, *variables: Var) -> Var:
        shapes = [var.shape for var in variables]
        if not all(shapes):
            msg = f"The inputs have to have at least 1 event dimension (received {shapes})"
            raise ValueError(msg)
        if len({shape[:-1] for shape in shapes}) > 1:
            msg = f"The inputs can only differ in their last dimension (received {shapes})"
            raise ValueError(msg)
        shape = (*shapes[0][:-1], sum(shape[-1] for shape in shapes))
        return Var(combine_kinds(variables), shape, categories=_common_categories(variables))


class LessEqual(BroadcastOp):
    r"""Implement the comparison ``first <= second``, with the values 0
    and 1.

    In an expression, the event shapes of the inputs broadcast, see
    ``BroadcastOp``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import LessEqual
    >>> LessEqual().apply(torch.tensor([1.0, 3.0]), torch.tensor([2.0, 2.0]))
    tensor([1, 0])

    ```
    """

    num_inputs = 2

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        first, second = inputs
        return (first <= second).long()

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("int", variables[0].shape, categories=2)


class Ndtr(Op):
    r"""Implement the cumulative distribution function of the standard
    Normal law.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Ndtr
    >>> Ndtr().apply(torch.tensor([0.0]))
    tensor([0.5000])

    ```
    """

    num_inputs = 1

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return torch.special.ndtr(inputs[0])

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("float", variables[0].shape)


class Select(Op):
    r"""Implement the selection of one element of the last dimension.

    Args:
        index: The index of the element, non-negative.

    Raises:
        TypeError: if ``index`` is not an integer.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Select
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
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return inputs[0].select(-1, self._index).clone()

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        if not 0 <= self._index < var.shape[-1]:
            msg = f"`index` has to be in [0, {var.shape[-1]}) (received {self._index})"
            raise ValueError(msg)
        return Var(var.kind, var.shape[:-1], categories=var.categories)


class Stack(Op):
    r"""Implement the stack of tensors of the same shape along a new last
    dimension.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Stack
    >>> Stack().apply(torch.tensor([1, 2]), torch.tensor([3, 4]))
    tensor([[1, 3],
            [2, 4]])

    ```
    """

    num_inputs = None

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return torch.stack(inputs, dim=-1)

    @override
    def infer(self, *variables: Var) -> Var:
        shapes = [var.shape for var in variables]
        if len(set(shapes)) > 1:
            msg = f"The inputs have to have the same shape (received {shapes})"
            raise ValueError(msg)
        return Var(
            combine_kinds(variables),
            (*shapes[0], len(variables)),
            categories=_common_categories(variables),
        )


class Sum(Op):
    r"""Implement the sum over the last dimension.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Sum
    >>> Sum().apply(torch.tensor([[1, 2], [3, 4]]))
    tensor([3, 7])

    ```
    """

    num_inputs = 1
    min_event_ndim = 1

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return inputs[0].sum(dim=-1)

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        return Var("int" if var.kind == "bool" else var.kind, var.shape[:-1])


class Where(Op):
    r"""Implement the choice ``first`` where ``condition`` is not zero,
    else ``second``.

    The shape of ``condition`` is the start of the shape of the values.
    In an expression, the event shapes of ``first`` and ``second``
    broadcast.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Where
    >>> Where().apply(torch.tensor([1, 0]), torch.zeros(2, 2), torch.ones(2, 2))
    tensor([[0., 0.],
            [1., 1.]])

    ```
    """

    num_inputs = 3

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        condition, first, second = inputs
        ndim = max(first.ndim, second.ndim)
        condition = condition.view(*condition.shape, *[1] * (ndim - condition.ndim))
        return torch.where(condition != 0, first, second)

    @override
    def compute_batch(
        self, values: Sequence[torch.Tensor], *, rng: torch.Generator | Stream | int | None = None
    ) -> torch.Tensor:
        condition, first, second = values
        ndim = max(first.ndim, second.ndim)
        return self.apply(condition, insert_dims(first, ndim), insert_dims(second, ndim), rng=rng)

    @override
    def infer(self, *variables: Var) -> Var:
        condition, first, second = variables
        shape = tuple(torch.broadcast_shapes(first.shape, second.shape))
        if shape[: len(condition.shape)] != condition.shape:
            msg = (
                f"The shape of the condition {condition.shape} has to be the start of the shape "
                f"of the values {shape}"
            )
            raise ValueError(msg)
        return Var(
            combine_kinds((first, second)), shape, categories=_common_categories((first, second))
        )


def _common_categories(variables: tuple[Var, ...]) -> int | None:
    r"""Get the number of categories of values that combine several ones.

    Args:
        variables: The descriptions, at least one.

    Returns:
        The largest number of categories, or ``None`` if one has none.
    """
    categories = [var.categories for var in variables if var.categories is not None]
    return max(categories) if len(categories) == len(variables) else None
