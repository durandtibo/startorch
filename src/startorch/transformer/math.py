r"""Contain the elementwise transformers that have arguments."""

from __future__ import annotations

import math

from coola.validation import validate_finite, validate_ge, validate_int, validate_range

__all__ = ["Cast", "Clamp", "Logit", "Pow", "Round"]

import torch

from startorch.transformer.base import TensorTransformer


class Clamp(TensorTransformer):
    r"""Implement a tensor transformer that clamps the values.

    Args:
        min: The lower bound, or ``None``.
        max: The upper bound, or ``None``.

    Raises:
        ValueError: if ``min`` and ``max`` are both ``None``, if one is
            ``nan`` or if ``min`` is higher than ``max``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import Clamp
    >>> transformer = Clamp(min=0.0, max=1.0)
    >>> transformer.transform(torch.tensor([-1.0, 0.5, 2.0]))
    tensor([0.0000, 0.5000, 1.0000])

    ```
    """

    def __init__(self, min: float | None = None, max: float | None = None) -> None:  # noqa: A002
        super().__init__()
        if min is None and max is None:
            msg = "`min` and `max` cannot be both None"
            raise ValueError(msg)
        if min is not None:
            validate_ge(min, -math.inf, name="min")
        if max is not None:
            validate_ge(max, -math.inf if min is None else min, name="max")
        self._min = min
        self._max = max

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,  # noqa: ARG002
    ) -> torch.Tensor:
        return tensor.clamp(self._min, self._max)


class Pow(TensorTransformer):
    r"""Implement a tensor transformer that computes a power.

    Args:
        exponent: The exponent.

    Raises:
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
        self._exponent = exponent

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,  # noqa: ARG002
    ) -> torch.Tensor:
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

    def __init__(self, decimals: int = 0) -> None:
        super().__init__()
        validate_int(decimals, name="decimals")
        self._decimals = decimals

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,  # noqa: ARG002
    ) -> torch.Tensor:
        return tensor.round(decimals=self._decimals)


class Logit(TensorTransformer):
    r"""Implement a tensor transformer that computes the logit.

    Args:
        eps: The value used to clamp the input to ``[eps, 1 - eps]``,
            or ``None``.

    Raises:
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

    def __init__(self, eps: float | None = None) -> None:
        super().__init__()
        if eps is not None:
            validate_range(eps, 0.0, 0.5, name="eps")
        self._eps = eps

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,  # noqa: ARG002
    ) -> torch.Tensor:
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
        value = getattr(torch, dtype, None) if isinstance(dtype, str) else dtype
        if not isinstance(value, torch.dtype):
            msg = f"Incorrect data type: {dtype!r}"
            raise TypeError(msg)
        self._dtype = value

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,  # noqa: ARG002
    ) -> torch.Tensor:
        return tensor.to(self._dtype, copy=True)
