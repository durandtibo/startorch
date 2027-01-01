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

from startorch.core.op import Op
from startorch.core.var import Var, kind_of
from startorch.ops.utils import check_kind
from startorch.utils.number import to_python_number
from startorch.utils.validation import resolve_dtype

if TYPE_CHECKING:
    import torch

    from startorch.core.stream import Stream


class Clamp(Op):
    r"""Implement a operation that clamps the values.

    Args:
        min_value: The lower bound, or ``None``.
        max_value: The upper bound, or ``None``.

    Raises:
        TypeError: if a bound is not a number (a ``bool`` is not).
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
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (tensor,) = inputs
        return tensor.clamp(self._min_value, self._max_value)

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        check_kind(self, var, ("float", "int"))
        floating = isinstance(self._min_value, float) or isinstance(self._max_value, float)
        return Var("float" if floating else var.kind, var.shape)


class Round(Op):
    r"""Implement a operation that rounds the values.

    Args:
        decimals: The number of decimals.

    Raises:
        TypeError: if ``decimals`` is not an integer.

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
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (tensor,) = inputs
        return tensor.round(decimals=self._decimals)

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        check_kind(self, var, ("float",))
        return Var(var.kind, var.shape)


class Logit(Op):
    r"""Implement a operation that computes the logit.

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
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (tensor,) = inputs
        return tensor.logit(self._eps)

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("float", variables[0].shape)


class Cast(Op):
    r"""Implement a operation that changes the data type.

    Args:
        dtype: The target data type: a ``torch.dtype`` or its name
            (for example ``"float32"`` or ``"long"``).

    Raises:
        TypeError: if ``dtype`` is not a data type.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Cast
    >>> op = Cast("long")
    >>> op.apply(torch.tensor([1.7, -2.3]))
    tensor([ 1, -2])

    ```
    """

    def __init__(self, dtype: torch.dtype | str) -> None:
        super().__init__()
        self._dtype = resolve_dtype(dtype)

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (tensor,) = inputs
        return tensor.to(self._dtype, copy=True)

    @override
    def infer(self, *variables: Var) -> Var:
        return Var(kind_of(self._dtype), variables[0].shape)
