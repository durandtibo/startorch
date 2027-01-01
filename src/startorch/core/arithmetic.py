r"""Contain the operations that the operators of the expressions use,
and the base class of the operations that broadcast their inputs."""

from __future__ import annotations

__all__ = ["Add", "BroadcastOp", "Div", "MatMul", "Mul", "Neg", "Pow", "Sub"]

import functools
from abc import ABC
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from coola.validation import validate_finite, validate_in
from typing_extensions import override

from startorch.core.expr import OPERATORS
from startorch.core.op import Op
from startorch.core.var import Var, combine_kinds
from startorch.utils.number import to_python_number

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.stream import Stream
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
    def infer_var(self, *variables: Var) -> Any:
        shapes = [var.shape for var in variables]
        try:
            shape = tuple(torch.broadcast_shapes(*shapes))
        except RuntimeError as exc:
            msg = f"The event shapes of the inputs cannot be broadcast (received {shapes})"
            raise ValueError(msg) from exc
        return super().infer_var(*(replace(var, shape=shape) for var in variables))

    @override
    def compute_batch(
        self, values: Sequence[torch.Tensor], *, rng: torch.Generator | Stream | int | None = None
    ) -> Any:
        ndim = max(value.ndim for value in values)
        # ``torch`` broadcasts the values once they have the same number of dimensions
        aligned = [value if value.ndim == ndim else _insert_dims(value, ndim) for value in values]
        return super().compute_batch(aligned, rng=rng)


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


def _insert_dims(value: torch.Tensor, ndim: int) -> torch.Tensor:
    r"""Insert dimensions of length 1 after the dimension of the examples.

    Args:
        value: The values, of shape ``(num_examples, *event)``.
        ndim: The number of dimensions of the result, at least
            ``value.ndim``.

    Returns:
        The values with ``ndim`` dimensions.
    """
    return value.reshape(value.shape[0], *[1] * (ndim - value.ndim), *value.shape[1:])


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
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return functools.reduce(torch.add, inputs[1:], inputs[0].clone())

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
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return functools.reduce(torch.mul, inputs[1:], inputs[0].clone())

    @override
    def infer(self, *variables: Var) -> Var:
        return Var(combine_kinds(variables), variables[0].shape)


class Sub(BroadcastOp):
    r"""Implement the operation that computes ``left - right``.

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
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return torch.sub(*inputs)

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
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return torch.div(*inputs, rounding_mode=self._rounding_mode)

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
        TypeError: if ``exponent`` is not a number.
        ValueError: if ``exponent`` is not finite.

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
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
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

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Neg
    >>> Neg().apply(torch.tensor([-2.0, 1.0]))
    tensor([ 2., -1.])

    ```
    """

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (value,) = inputs
        return value.neg()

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
    def compute_batch(
        self, values: Sequence[torch.Tensor], *, rng: torch.Generator | Stream | int | None = None
    ) -> torch.Tensor:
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
        output = self.apply(_insert_dims(left, ndim), _insert_dims(right, ndim), rng=rng)
        if column:
            output = output.squeeze(-1)
        return output.squeeze(-1 if column else -2) if row else output

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return torch.matmul(*inputs)


OPERATORS.update(add=Add, sub=Sub, mul=Mul, truediv=Div, matmul=MatMul, pow=Pow, neg=Neg)
