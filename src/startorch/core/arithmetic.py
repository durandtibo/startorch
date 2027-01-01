r"""Contain the operations that the operators of the expressions use,
and the base class of the operations that broadcast their inputs."""

from __future__ import annotations

__all__ = [
    "Abs",
    "Add",
    "BroadcastOp",
    "Div",
    "Index",
    "Less",
    "LessEqual",
    "MatMul",
    "Mul",
    "Neg",
    "Pow",
    "Sub",
]

import functools
from abc import ABC
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from coola.validation import validate_finite, validate_in, validate_isinstance
from typing_extensions import override

from startorch.core.expr import OPERATORS
from startorch.core.op import Op
from startorch.core.var import Var, combine_kinds
from startorch.utils.number import to_python_number
from startorch.utils.tensor import insert_dims

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.var import Kind


class BroadcastOp(Op, ABC):
    r"""Define the base class of the elementwise operations on several
    inputs.

    In an expression, the event shapes of the inputs broadcast, and the
    values are aligned on the dimension of the examples, unlike the
    PyTorch broadcasting, which aligns the last dimensions.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Constant
    >>> from startorch.ops import Add
    >>> Add()(Constant(1.0), Constant(torch.tensor([1.0, 2.0]))).sample(2)
    tensor([[2., 3.],
            [2., 3.]])

    ```
    """

    @override
    def infer_var(self, *variables: Var) -> Var:
        shapes = [var.shape for var in variables]
        try:
            shape = tuple(torch.broadcast_shapes(*shapes))
        except RuntimeError as exc:
            msg = f"The event shapes of the inputs cannot be broadcast (received {shapes})"
            raise ValueError(msg) from exc
        return super().infer_var(*(replace(var, shape=shape) for var in variables))

    @override
    def compute_batch(self, values: Sequence[torch.Tensor]) -> Any:
        ndim = max(value.ndim for value in values)
        # ``torch`` broadcasts the values once they have the same number of dimensions
        aligned = [value if value.ndim == ndim else insert_dims(value, ndim) for value in values]
        return super().compute_batch(aligned)


def _check_not_bool(op: Op, kind: Kind) -> None:
    r"""Check that the values of an arithmetic operation are not boolean.

    Args:
        op: The operation.
        kind: The kind of the values.

    Raises:
        TypeError: if the kind is ``'bool'``.
    """
    if kind == "bool":
        msg = f"{type(op).__qualname__} does not support values of kind 'bool'"
        raise TypeError(msg)


class Abs(Op):
    r"""Implement the operation that computes the absolute value of each
    value.

    Raises:
        TypeError: when a model is built, if an input is boolean.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Abs
    >>> Abs().apply(torch.tensor([-2.0, 1.0]))
    tensor([2., 1.])

    ```
    """

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (value,) = inputs
        return value.abs()

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        _check_not_bool(self, var.kind)
        return Var(var.kind, var.shape)


class Less(BroadcastOp):
    r"""Implement the comparison ``first < second``, with the values 0 and
    1.

    In an expression, the event shapes of the inputs broadcast, see
    ``BroadcastOp``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Less
    >>> Less().apply(torch.tensor([1.0, 2.0]), torch.tensor([2.0, 2.0]))
    tensor([1, 0])

    ```
    """

    num_inputs: ClassVar[int | None] = 2

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        first, second = inputs
        return (first < second).long()

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("int", variables[0].shape, categories=2)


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

    num_inputs: ClassVar[int | None] = 2

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        first, second = inputs
        return (first <= second).long()

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("int", variables[0].shape, categories=2)


class Index(Op):
    r"""Implement the indexing of the event dimensions: ``value[index]``
    for each example.

    The kind and the number of categories are kept. In an expression,
    the index applies to each example, and ``apply`` follows the
    indexing of ``torch``.

    Args:
        index: One item, or a list or a tuple of items, one for each
            indexed dimension. An item is an integer, a ``slice`` with a
            positive step, ``...``, or their text form such as ``"1:3"``
            and ``"..."``.

    Raises:
        TypeError: if an item is not an integer, a slice, ``...`` or a
            string.
        ValueError: if a string is not a slice, a step is not positive or
            there is more than one ``...``, and, when a model is built,
            if the index does not fit in the event shape.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Index
    >>> Index([..., 0]).apply(torch.tensor([[1, 2], [3, 4]]))
    tensor([1, 3])

    ```
    """

    def __init__(self, index: object) -> None:
        super().__init__()
        items = index if isinstance(index, (list, tuple)) else [index]
        self._index = [_encode_index(item) for item in items]
        if self._index.count("...") > 1:
            msg = f"`index` can have only one '...' (received {self._index})"
            raise ValueError(msg)
        self._items = tuple(_decode_index(item) for item in self._index)

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (value,) = inputs
        return value[self._items].clone()

    @override
    def compute_batch(self, values: Sequence[torch.Tensor]) -> torch.Tensor:
        (value,) = values
        # the first dimension is the one of the examples, which is not indexed
        return value[(slice(None), *self._items)].clone()

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        try:
            # the shape of the selection of one example, computed without data
            shape = torch.empty(var.shape, device="meta")[self._items].shape
        except IndexError as exc:
            msg = f"The index {self._index} does not fit in the event shape {var.shape}"
            raise ValueError(msg) from exc
        return Var(var.kind, tuple(shape), categories=var.categories)


def _encode_index(item: object) -> int | str:
    r"""Write an item of an index with plain data.

    Args:
        item: An integer, a slice, ``...`` or their text form.

    Returns:
        The integer, or the text form of the slice or of ``...``.

    Raises:
        TypeError: if the item or a bound of a slice has not a supported
            type.
    """
    if item is Ellipsis:
        return "..."
    if isinstance(item, slice):
        parts = (item.start, item.stop, item.step)
        for part in parts:
            if part is not None:
                validate_isinstance(part, int, name="slice bound")
        start, stop, step = ("" if part is None else str(int(part)) for part in parts)
        return f"{start}:{stop}:{step}" if step else f"{start}:{stop}"
    if isinstance(item, str):
        return item
    if isinstance(item, int):
        return int(item)
    msg = f"An index has to be an integer, a slice or '...' (received {type(item).__name__})"
    raise TypeError(msg)


def _decode_index(item: int | str) -> Any:
    r"""Get the item of an index from its plain form.

    Args:
        item: An integer, or the text form of a slice or of ``...``.

    Returns:
        The integer, the slice or ``...``.

    Raises:
        ValueError: if the text is not a slice or the step is not
            positive.
    """
    if isinstance(item, int):
        return item
    if item == "...":
        return Ellipsis
    parts = item.split(":")
    try:
        bounds = [int(part) if part else None for part in parts]
    except ValueError as exc:
        msg = f"An index has to be an integer, a slice or '...' (received {item!r})"
        raise ValueError(msg) from exc
    if len(bounds) not in (2, 3):
        msg = f"An index has to be an integer, a slice or '...' (received {item!r})"
        raise ValueError(msg)
    if len(bounds) == 3 and bounds[2] is not None and bounds[2] < 1:
        msg = f"The step of a slice has to be positive (received {item!r})"
        raise ValueError(msg)
    return slice(*bounds)


class Add(BroadcastOp):
    r"""Implement the operation that computes the sum of its inputs.

    It accepts any positive number of inputs.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Add
    >>> Add().apply(torch.tensor([6.0]), torch.tensor([4.0]))
    tensor([10.])

    ```
    """

    num_inputs: ClassVar[int | None] = None

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return functools.reduce(torch.add, inputs[1:], inputs[0].clone())

    @override
    def invert(
        self, output: torch.Tensor, inputs: Sequence[torch.Tensor | None]
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        value = functools.reduce(torch.sub, [x for x in inputs if x is not None], output.clone())
        return value, torch.zeros_like(output)

    @override
    def infer(self, *variables: Var) -> Var:
        return Var(combine_kinds(variables), variables[0].shape)


class Mul(BroadcastOp):
    r"""Implement the operation that computes the product of its inputs.

    It accepts any positive number of inputs.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Mul
    >>> Mul().apply(torch.tensor([6.0]), torch.tensor([4.0]))
    tensor([24.])

    ```
    """

    num_inputs: ClassVar[int | None] = None

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return functools.reduce(torch.mul, inputs[1:], inputs[0].clone())

    @override
    def invert(
        self, output: torch.Tensor, inputs: Sequence[torch.Tensor | None]
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        others = [x for x in inputs if x is not None]
        factor = functools.reduce(torch.mul, others[1:], others[0].clone()) if others else None
        if factor is None or (factor == 0).any():
            return None
        return output / factor, factor.abs().to(output.dtype).log().broadcast_to(output.shape)

    @override
    def infer(self, *variables: Var) -> Var:
        return Var(combine_kinds(variables), variables[0].shape)


class Sub(BroadcastOp):
    r"""Implement the operation that computes ``left - right``.

    Raises:
        TypeError: when a model is built, if an input is boolean.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Sub
    >>> Sub().apply(torch.tensor([6.0]), torch.tensor([4.0]))
    tensor([2.])

    ```
    """

    num_inputs: ClassVar[int | None] = 2

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return torch.sub(*inputs)

    @override
    def invert(
        self, output: torch.Tensor, inputs: Sequence[torch.Tensor | None]
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        first, second = inputs
        if first is None:
            (second,) = [x for x in inputs if x is not None]
            value = output + second
        else:
            value = first - output
        return value, torch.zeros_like(output)

    @override
    def infer(self, *variables: Var) -> Var:
        for var in variables:
            _check_not_bool(self, var.kind)
        return Var(combine_kinds(variables), variables[0].shape)


class Div(BroadcastOp):
    r"""Implement the operation that computes ``left / right``.

    Args:
        rounding_mode: ``None``, ``"trunc"`` or ``"floor"``, as in
            ``torch.div``.

    Raises:
        ValueError: if ``rounding_mode`` is not valid.
        TypeError: when a model is built, if ``rounding_mode`` is not
            ``None`` and an input is boolean.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Div
    >>> Div().apply(torch.tensor([6.0]), torch.tensor([4.0]))
    tensor([1.5000])

    ```
    """

    num_inputs: ClassVar[int | None] = 2

    def __init__(self, *, rounding_mode: str | None = None) -> None:
        super().__init__()
        validate_in(rounding_mode, (None, "trunc", "floor"), name="rounding_mode")
        self._rounding_mode = rounding_mode

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return torch.div(*inputs, rounding_mode=self._rounding_mode)

    @override
    def invert(
        self, output: torch.Tensor, inputs: Sequence[torch.Tensor | None]
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        # only the numerator, with a true division
        divisors = [x for x in inputs[1:] if x is not None]
        if inputs[0] is not None or self._rounding_mode is not None or (divisors[0] == 0).any():
            return None
        second = divisors[0]
        ldj = -second.abs().to(output.dtype).log()
        return output * second, ldj.broadcast_to(output.shape)

    @override
    def infer(self, *variables: Var) -> Var:
        kind = "float"
        if self._rounding_mode is not None:
            kind = combine_kinds(variables)
            _check_not_bool(self, kind)
        return Var(kind, variables[0].shape)


class Pow(Op):
    r"""Implement the operation that computes a power.

    Args:
        exponent: The exponent.

    Raises:
        TypeError: if ``exponent`` is not a number, or when a model is
            built, if the input is boolean.
        ValueError: if ``exponent`` is not finite, or when a model is
            built, if integers are raised to a negative integer power.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Pow
    >>> op = Pow(2)
    >>> op.apply(torch.tensor([1.0, 3.0]))
    tensor([1., 9.])

    ```
    """

    def __init__(self, exponent: float) -> None:
        super().__init__()
        validate_finite(exponent, name="exponent")
        self._exponent = to_python_number(exponent)

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (tensor,) = inputs
        return tensor.pow(self._exponent)

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        _check_not_bool(self, var.kind)
        kind = "float" if isinstance(self._exponent, float) else var.kind
        if kind == "int" and self._exponent < 0:
            msg = f"Integers cannot be raised to a negative integer power ({self._exponent})"
            raise ValueError(msg)
        return Var(kind, var.shape)


class Neg(Op):
    r"""Implement the operation that computes the opposite of each value.

    Raises:
        TypeError: when a model is built, if an input is boolean.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Neg
    >>> Neg().apply(torch.tensor([-2.0, 1.0]))
    tensor([ 2., -1.])

    ```
    """

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (value,) = inputs
        return value.neg()

    @override
    def invert(
        self, output: torch.Tensor, inputs: Sequence[torch.Tensor | None]
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        del inputs  # the only input is the one to find
        return output.neg(), torch.zeros_like(output)

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        _check_not_bool(self, var.kind)
        return Var(var.kind, var.shape)


class MatMul(Op):
    r"""Implement the operation that computes the matrix product of each
    example: ``left @ right``.

    In an expression, the last event dimension of ``left`` and the
    first of the last two of ``right`` have the same length, a vector
    is a row on the left and a column on the right, and the dimensions
    before the matrices broadcast. ``apply`` follows ``torch.matmul``.

    Raises:
        ValueError: when the model is built, if an input has no event
            dimension or the shapes do not match.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.core import Constant
    >>> from startorch.ops import MatMul
    >>> MatMul()(Constant(torch.tensor([1.0, 2.0])), torch.eye(2)).sample(1)
    tensor([[1., 2.]])

    ```
    """

    num_inputs: ClassVar[int | None] = 2

    @override
    def infer(self, *variables: Var) -> Var:
        left, right = variables
        if not left.shape or not right.shape:
            msg = f"MatMul needs event dimensions (received {left.shape} and {right.shape})"
            raise ValueError(msg)
        try:
            # the shape of the product of one example, computed without data
            shape = torch.matmul(
                torch.empty(left.shape, device="meta"), torch.empty(right.shape, device="meta")
            ).shape
        except RuntimeError as exc:
            msg = f"The matrices cannot be multiplied (received {left.shape} and {right.shape})"
            raise ValueError(msg) from exc
        kind = combine_kinds(variables)
        _check_not_bool(self, kind)
        return Var(kind, tuple(shape))

    @override
    def compute_batch(self, values: Sequence[torch.Tensor]) -> torch.Tensor:
        left, right = values
        # ``torch.matmul`` does not promote the data types
        dtype = torch.promote_types(left.dtype, right.dtype)
        left, right = left.to(dtype), right.to(dtype)
        row, column = left.ndim == 2, right.ndim == 2
        if row:
            left = left.unsqueeze(1)
        if column:
            right = right.unsqueeze(2)
        ndim = max(left.ndim, right.ndim)
        output = self.apply(insert_dims(left, ndim), insert_dims(right, ndim))
        if column:
            output = output.squeeze(-1)
        return output.squeeze(-1 if column else -2) if row else output

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return torch.matmul(*inputs)


OPERATORS.update(
    abs=Abs,
    add=Add,
    getitem=Index,
    le=LessEqual,
    lt=Less,
    matmul=MatMul,
    mul=Mul,
    neg=Neg,
    pow=Pow,
    sub=Sub,
    truediv=Div,
)
