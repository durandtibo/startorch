r"""Contain the elementwise operations without argument."""

from __future__ import annotations

__all__ = [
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
    "Rsqrt",
    "Sigmoid",
    "Sin",
    "Sinc",
    "Sinh",
    "Sqrt",
    "Tan",
    "Tanh",
]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.op import Op
from startorch.core.var import Var
from startorch.ops.utils import check_kind

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from startorch.core.var import Kind


class _Elementwise(Op):
    r"""Define the base class of the elementwise operations without
    argument.

    A child class sets ``_function``.
    """

    # ``True`` if the output has the kind of the input, not always floating
    _keeps_kind: ClassVar[bool] = False

    # the kinds of the inputs that ``_function`` accepts
    _kinds: ClassVar[tuple[Kind, ...]] = ("float", "int", "bool")

    _function: ClassVar[Callable[[torch.Tensor], torch.Tensor]]

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (value,) = inputs
        return self._function(value)

    @override
    def infer(self, *variables: Var) -> Var:
        (var,) = variables
        check_kind(self, var, self._kinds)
        return Var(var.kind if self._keeps_kind else "float", var.shape)


class Acosh(_Elementwise):
    r"""Implement the operation that computes the inverse hyperbolic
    cosine of each value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Acosh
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
    >>> from startorch.ops import Asinh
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
    >>> from startorch.ops import Atanh
    >>> Atanh().apply(torch.tensor([0.0]))
    tensor([0.])

    ```
    """

    _function = staticmethod(torch.atanh)


class Ceil(_Elementwise):
    r"""Implement the operation that computes the ceiling of each value.

    Raises:
        TypeError: when a model is built, if an input is boolean.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Ceil
    >>> Ceil().apply(torch.tensor([0.5, -1.5]))
    tensor([ 1., -1.])

    ```
    """

    _keeps_kind = True
    _kinds = ("float", "int")

    _function = staticmethod(torch.ceil)


class Cos(_Elementwise):
    r"""Implement the operation that computes the cosine of each value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Cos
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
    >>> from startorch.ops import Cosh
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
    >>> from startorch.ops import Exp
    >>> Exp().apply(torch.tensor([0.0]))
    tensor([1.])

    ```
    """

    _function = staticmethod(torch.exp)

    @override
    def invert(
        self, output: torch.Tensor, inputs: Sequence[torch.Tensor | None]
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        del inputs  # the only input is the one to find
        positive = output > 0
        value = torch.where(positive, output, torch.ones_like(output)).log()
        return value, value.masked_fill(~positive, torch.inf)


class Expm1(_Elementwise):
    r"""Implement the operation that computes ``exp(x) - 1`` of each value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Expm1
    >>> Expm1().apply(torch.tensor([0.0]))
    tensor([0.])

    ```
    """

    _function = staticmethod(torch.expm1)


class Floor(_Elementwise):
    r"""Implement the operation that computes the floor of each value.

    Raises:
        TypeError: when a model is built, if an input is boolean.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Floor
    >>> Floor().apply(torch.tensor([0.5, -1.5]))
    tensor([ 0., -2.])

    ```
    """

    _keeps_kind = True
    _kinds = ("float", "int")

    _function = staticmethod(torch.floor)


class Frac(_Elementwise):
    r"""Implement the operation that computes the fractional part of each
    value.

    Raises:
        TypeError: when a model is built, if the input is not floating.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Frac
    >>> Frac().apply(torch.tensor([2.5, -1.25]))
    tensor([ 0.5000, -0.2500])

    ```
    """

    _keeps_kind = True

    _kinds = ("float",)

    _function = staticmethod(torch.frac)


class Log(_Elementwise):
    r"""Implement the operation that computes the natural logarithm of
    each value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Log
    >>> Log().apply(torch.tensor([1.0]))
    tensor([0.])

    ```
    """

    _function = staticmethod(torch.log)

    @override
    def invert(
        self, output: torch.Tensor, inputs: Sequence[torch.Tensor | None]
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        del inputs  # the only input is the one to find
        return output.exp(), output.neg()


class Log1p(_Elementwise):
    r"""Implement the operation that computes ``log(1 + x)`` of each
    value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Log1p
    >>> Log1p().apply(torch.tensor([0.0]))
    tensor([0.])

    ```
    """

    _function = staticmethod(torch.log1p)


class Rsqrt(_Elementwise):
    r"""Implement the operation that computes the reciprocal of the
    square root of each value.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.ops import Rsqrt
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
    >>> from startorch.ops import Sigmoid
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
    >>> from startorch.ops import Sin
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
    >>> from startorch.ops import Sinc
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
    >>> from startorch.ops import Sinh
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
    >>> from startorch.ops import Sqrt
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
    >>> from startorch.ops import Tan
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
    >>> from startorch.ops import Tanh
    >>> Tanh().apply(torch.tensor([0.0]))
    tensor([0.])

    ```
    """

    _function = staticmethod(torch.tanh)
