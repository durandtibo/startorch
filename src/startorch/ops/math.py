r"""Contain the elementwise operations that have arguments."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from coola.validation import (
    validate_ge,
    validate_int,
    validate_number,
    validate_range,
)

__all__ = ["Cast", "Clamp", "Logit", "Round"]

from typing_extensions import override

from startorch.core.expr import check_in_categories
from startorch.core.op import Op
from startorch.core.var import Var, kind_of
from startorch.ops.utils import check_kind
from startorch.utils.number import to_python_number
from startorch.utils.validation import resolve_dtype

if TYPE_CHECKING:
    import torch


class Clamp(Op):
    r"""Implement an operation that clamps the values.

    Args:
        min_value: The lower bound, or ``None``.
        max_value: The upper bound, or ``None``.

    Raises:
        TypeError: if a bound is not a number (a ``bool`` is not), or
            when a model is built, if the input is boolean.
        ValueError: if ``min_value`` and ``max_value`` are both
            ``None``, if one is ``nan`` or if ``min_value`` is higher
            than ``max_value``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Clamp
    >>> op = Clamp(min_value=0.0, max_value=1.0)
    >>> op.apply(torch.tensor([-1.0, 0.5, 2.0]))
    tensor([0.0000, 0.5000, 1.0000])

    ```
    """

    def __init__(self, *, min_value: float | None = None, max_value: float | None = None) -> None:
        super().__init__()
        if min_value is None and max_value is None:
            msg = "`min_value` and `max_value` cannot be both None"
            raise ValueError(msg)
        if min_value is not None:
            validate_number(min_value, name="min_value")
            validate_ge(min_value, -math.inf, name="min_value")
        if max_value is not None:
            validate_number(max_value, name="max_value")
            validate_ge(max_value, -math.inf if min_value is None else min_value, name="max_value")
        self._min_value = None if min_value is None else to_python_number(min_value)
        self._max_value = None if max_value is None else to_python_number(max_value)

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (tensor,) = inputs
        return tensor.clamp(self._min_value, self._max_value)

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        check_kind(self, var, ("float", "int"))
        floating = isinstance(self._min_value, float) or isinstance(self._max_value, float)
        return Var("float" if floating else var.kind, var.shape)


class Round(Op):
    r"""Implement an operation that rounds the values.

    Args:
        decimals: The number of decimals.

    Raises:
        TypeError: if ``decimals`` is not an integer, or when a model is
            built, if the input is not floating.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Round
    >>> op = Round(decimals=1)
    >>> op.apply(torch.tensor([1.26, 2.0]))
    tensor([1.3000, 2.0000])

    ```
    """

    def __init__(self, *, decimals: int = 0) -> None:
        super().__init__()
        validate_int(decimals, name="decimals")
        self._decimals = decimals

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (tensor,) = inputs
        return tensor.round(decimals=self._decimals)

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        check_kind(self, var, ("float",))
        return Var(var.kind, var.shape)


class Logit(Op):
    r"""Implement an operation that computes the logit.

    Args:
        eps: The value used to clamp the input to ``[eps, 1 - eps]``,
            or ``None``.

    Raises:
        TypeError: if ``eps`` is not a number.
        ValueError: if ``eps`` is not in ``[0, 0.5]``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Logit
    >>> op = Logit(eps=0.1)
    >>> op.apply(torch.tensor([0.0, 0.5]))
    tensor([-2.1972,  0.0000])

    ```
    """

    def __init__(self, *, eps: float | None = None) -> None:
        super().__init__()
        if eps is not None:
            validate_number(eps, name="eps")
            validate_range(eps, 0.0, 0.5, name="eps")
        self._eps = None if eps is None else to_python_number(eps)

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (tensor,) = inputs
        return tensor.logit(self._eps)

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("float", variables[0].shape)


class Cast(Op):
    r"""Implement an operation that changes the data type.

    Args:
        dtype: The target data type: a ``torch.dtype`` or its name
            (for example ``"float32"`` or ``"long"``).
        num_categories: The number of categories of the output, for an
            integer data type: the values have to be in
            ``[0, num_categories)``. ``None`` keeps the categories of
            integer inputs.

    Raises:
        TypeError: if ``dtype`` is not a data type or
            ``num_categories`` is not an integer.
        ValueError: if ``num_categories`` is lower than 1 or is given
            with a ``dtype`` that is not an integer data type, or at
            application if a value is not in ``[0, num_categories)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Cast
    >>> op = Cast("long")
    >>> op.apply(torch.tensor([1.7, -2.3]))
    tensor([ 1, -2])

    ```
    """

    def __init__(self, dtype: torch.dtype | str, *, num_categories: int | None = None) -> None:
        super().__init__()
        self._dtype = resolve_dtype(dtype)
        if num_categories is not None:
            validate_int(num_categories, name="num_categories")
            validate_ge(num_categories, 1, name="num_categories")
            if kind_of(self._dtype) != "int":
                msg = f"Only integer data types have categories (received {self._dtype})"
                raise ValueError(msg)
            num_categories = int(num_categories)
        self._num_categories = num_categories

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (tensor,) = inputs
        output = tensor.to(self._dtype, copy=True)
        if self._num_categories is not None:
            check_in_categories(output, self._num_categories)
        return output

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        kind = kind_of(self._dtype)
        categories = self._num_categories
        if categories is None and kind == "int":
            categories = var.categories
        return Var(kind, var.shape, categories=categories)
