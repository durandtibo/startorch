r"""Contain the elementwise transformers that have arguments."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from coola.validation import (
    validate_finite,
    validate_ge,
    validate_int,
    validate_number,
    validate_range,
)

__all__ = ["Cast", "Clamp", "Logit", "Pow", "Round"]


from startorch.transformer.base import TensorTransformer
from startorch.utils.number import to_python_number
from startorch.utils.validation import resolve_dtype

if TYPE_CHECKING:
    import torch


class Clamp(TensorTransformer):
    r"""Implement a tensor transformer that clamps the values.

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
    >>> from startorch.transformer import Clamp
    >>> transformer = Clamp(min_value=0.0, max_value=1.0)
    >>> transformer.transform(torch.tensor([-1.0, 0.5, 2.0]))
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

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        del rng  # unused: part of the signature of the base class
        return tensor.clamp(self._min_value, self._max_value)


class Pow(TensorTransformer):
    r"""Implement a tensor transformer that computes a power.

    Args:
        exponent: The exponent.

    Raises:
        TypeError: if ``exponent`` is not a number.
        ValueError: if ``exponent`` is not finite.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import Pow
    >>> transformer = Pow(2)
    >>> transformer.transform(torch.tensor([1.0, 3.0]))
    tensor([1., 9.])

    ```
    """

    def __init__(self, exponent: float) -> None:
        super().__init__()
        validate_finite(exponent, name="exponent")
        self._exponent = to_python_number(exponent)

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        del rng  # unused: part of the signature of the base class
        return tensor.pow(self._exponent)


class Round(TensorTransformer):
    r"""Implement a tensor transformer that rounds the values.

    Args:
        decimals: The number of decimals.

    Raises:
        TypeError: if ``decimals`` is not an integer.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import Round
    >>> transformer = Round(decimals=1)
    >>> transformer.transform(torch.tensor([1.26, 2.0]))
    tensor([1.3000, 2.0000])

    ```
    """

    def __init__(self, *, decimals: int = 0) -> None:
        super().__init__()
        validate_int(decimals, name="decimals")
        self._decimals = decimals

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        del rng  # unused: part of the signature of the base class
        return tensor.round(decimals=self._decimals)


class Logit(TensorTransformer):
    r"""Implement a tensor transformer that computes the logit.

    Args:
        eps: The value used to clamp the input to ``[eps, 1 - eps]``,
            or ``None``.

    Raises:
        TypeError: if ``eps`` is not a number.
        ValueError: if ``eps`` is not in ``[0, 0.5]``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import Logit
    >>> transformer = Logit(eps=0.1)
    >>> transformer.transform(torch.tensor([0.0, 0.5]))
    tensor([-2.1972,  0.0000])

    ```
    """

    def __init__(self, *, eps: float | None = None) -> None:
        super().__init__()
        if eps is not None:
            validate_number(eps, name="eps")
            validate_range(eps, 0.0, 0.5, name="eps")
        self._eps = None if eps is None else to_python_number(eps)

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        del rng  # unused: part of the signature of the base class
        return tensor.logit(self._eps)


class Cast(TensorTransformer):
    r"""Implement a tensor transformer that changes the data type.

    Args:
        dtype: The target data type: a ``torch.dtype`` or its name
            (for example ``"float32"`` or ``"long"``).

    Raises:
        TypeError: if ``dtype`` is not a data type.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import Cast
    >>> transformer = Cast("long")
    >>> transformer.transform(torch.tensor([1.7, -2.3]))
    tensor([ 1, -2])

    ```
    """

    def __init__(self, dtype: torch.dtype | str) -> None:
        super().__init__()
        self._dtype = resolve_dtype(dtype)

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,
    ) -> torch.Tensor:
        del rng  # unused: part of the signature of the base class
        return tensor.to(self._dtype, copy=True)
