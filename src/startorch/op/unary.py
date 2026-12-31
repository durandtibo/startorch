r"""Contain the elementwise operations without argument."""

from __future__ import annotations

__all__ = [
    "Abs",
    "Acosh",
    "Asinh",
    "Atanh",
    "Ceil",
    "Cos",
    "Cosh",
    "Exp",
    "Expm1",
    "Floor",
    "Frac",
    "Log",
    "Log1p",
    "Neg",
    "Rsqrt",
    "Sigmoid",
    "Sin",
    "Sinc",
    "Sinh",
    "Sqrt",
    "Tan",
    "Tanh",
]

from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.op import Op

if TYPE_CHECKING:
    from collections.abc import Callable

    from startorch.core.field import Field
    from startorch.core.stream import Stream


class _Elementwise(Op):
    r"""Define the base class of the elementwise operations without
    argument.

    A child class sets ``_function``.
    """

    # ``True`` if the output has the kind of the input, not always floating
    _keeps_kind: ClassVar[bool] = False

    _function: ClassVar[Callable[[torch.Tensor], torch.Tensor]]

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (value,) = inputs
        return self._function(value)

    @override
    def _infer(self, *fields: Field) -> Field:
        (field,) = fields
        return field if self._keeps_kind else replace(field, kind="float")


class Abs(_Elementwise):
    r"""Implement the operation that computes the absolute value of each
    value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Abs
    >>> Abs().apply(torch.tensor([-2.0, 1.0]))
    tensor([2., 1.])

    ```
    """

    _keeps_kind = True

    _function = staticmethod(torch.abs)


class Acosh(_Elementwise):
    r"""Implement the operation that computes the inverse hyperbolic
    cosine of each value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Acosh
    >>> Acosh().apply(torch.tensor([1.0]))
    tensor([0.])

    ```
    """

    _function = staticmethod(torch.acosh)


class Asinh(_Elementwise):
    r"""Implement the operation that computes the inverse hyperbolic sine
    of each value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Asinh
    >>> Asinh().apply(torch.tensor([0.0]))
    tensor([0.])

    ```
    """

    _function = staticmethod(torch.asinh)


class Atanh(_Elementwise):
    r"""Implement the operation that computes the inverse hyperbolic
    tangent of each value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Atanh
    >>> Atanh().apply(torch.tensor([0.0]))
    tensor([0.])

    ```
    """

    _function = staticmethod(torch.atanh)


class Ceil(_Elementwise):
    r"""Implement the operation that computes the ceiling of each value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Ceil
    >>> Ceil().apply(torch.tensor([0.5, -1.5]))
    tensor([ 1., -1.])

    ```
    """

    _keeps_kind = True

    _function = staticmethod(torch.ceil)


class Cos(_Elementwise):
    r"""Implement the operation that computes the cosine of each value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Cos
    >>> Cos().apply(torch.tensor([0.0]))
    tensor([1.])

    ```
    """

    _function = staticmethod(torch.cos)


class Cosh(_Elementwise):
    r"""Implement the operation that computes the hyperbolic cosine of
    each value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Cosh
    >>> Cosh().apply(torch.tensor([0.0]))
    tensor([1.])

    ```
    """

    _function = staticmethod(torch.cosh)


class Exp(_Elementwise):
    r"""Implement the operation that computes the exponential of each
    value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Exp
    >>> Exp().apply(torch.tensor([0.0]))
    tensor([1.])

    ```
    """

    _function = staticmethod(torch.exp)


class Expm1(_Elementwise):
    r"""Implement the operation that computes ``exp(x) - 1`` of each value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Expm1
    >>> Expm1().apply(torch.tensor([0.0]))
    tensor([0.])

    ```
    """

    _function = staticmethod(torch.expm1)


class Floor(_Elementwise):
    r"""Implement the operation that computes the floor of each value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Floor
    >>> Floor().apply(torch.tensor([0.5, -1.5]))
    tensor([ 0., -2.])

    ```
    """

    _keeps_kind = True

    _function = staticmethod(torch.floor)


class Frac(_Elementwise):
    r"""Implement the operation that computes the fractional part of each
    value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Frac
    >>> Frac().apply(torch.tensor([2.5, -1.25]))
    tensor([ 0.5000, -0.2500])

    ```
    """

    _keeps_kind = True

    _function = staticmethod(torch.frac)


class Log(_Elementwise):
    r"""Implement the operation that computes the natural logarithm of
    each value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Log
    >>> Log().apply(torch.tensor([1.0]))
    tensor([0.])

    ```
    """

    _function = staticmethod(torch.log)


class Log1p(_Elementwise):
    r"""Implement the operation that computes ``log(1 + x)`` of each
    value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Log1p
    >>> Log1p().apply(torch.tensor([0.0]))
    tensor([0.])

    ```
    """

    _function = staticmethod(torch.log1p)


class Neg(_Elementwise):
    r"""Implement the operation that computes the opposite of each value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Neg
    >>> Neg().apply(torch.tensor([-2.0, 1.0]))
    tensor([ 2., -1.])

    ```
    """

    _keeps_kind = True

    _function = staticmethod(torch.neg)


class Rsqrt(_Elementwise):
    r"""Implement the operation that computes the reciprocal of the
    square root of each value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Rsqrt
    >>> Rsqrt().apply(torch.tensor([4.0]))
    tensor([0.5000])

    ```
    """

    _function = staticmethod(torch.rsqrt)


class Sigmoid(_Elementwise):
    r"""Implement the operation that computes the sigmoid of each value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Sigmoid
    >>> Sigmoid().apply(torch.tensor([0.0]))
    tensor([0.5000])

    ```
    """

    _function = staticmethod(torch.sigmoid)


class Sin(_Elementwise):
    r"""Implement the operation that computes the sine of each value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Sin
    >>> Sin().apply(torch.tensor([0.0]))
    tensor([0.])

    ```
    """

    _function = staticmethod(torch.sin)


class Sinc(_Elementwise):
    r"""Implement the operation that computes the normalized sinc of each
    value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Sinc
    >>> Sinc().apply(torch.tensor([0.0]))
    tensor([1.])

    ```
    """

    _function = staticmethod(torch.sinc)


class Sinh(_Elementwise):
    r"""Implement the operation that computes the hyperbolic sine of each
    value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Sinh
    >>> Sinh().apply(torch.tensor([0.0]))
    tensor([0.])

    ```
    """

    _function = staticmethod(torch.sinh)


class Sqrt(_Elementwise):
    r"""Implement the operation that computes the square root of each
    value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Sqrt
    >>> Sqrt().apply(torch.tensor([4.0, 9.0]))
    tensor([2., 3.])

    ```
    """

    _function = staticmethod(torch.sqrt)


class Tan(_Elementwise):
    r"""Implement the operation that computes the tangent of each value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Tan
    >>> Tan().apply(torch.tensor([0.0]))
    tensor([0.])

    ```
    """

    _function = staticmethod(torch.tan)


class Tanh(_Elementwise):
    r"""Implement the operation that computes the hyperbolic tangent of
    each value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.op import Tanh
    >>> Tanh().apply(torch.tensor([0.0]))
    tensor([0.])

    ```
    """

    _function = staticmethod(torch.tanh)
