r"""Contain the tensor generators that combine tensor generators."""

from __future__ import annotations

__all__ = ["Add", "Div", "Fmod", "Mul", "Sub"]

from typing import TYPE_CHECKING

import torch

from startorch.tensor.base import TensorGenerator

if TYPE_CHECKING:
    from collections.abc import Sequence


class Add(TensorGenerator):
    r"""Implement a tensor generator that adds the values of several
    tensor generators.

    Args:
        terms: The terms. Each term is a number, a tensor generator or
            the configuration of a tensor generator.

    Raises:
        ValueError: if ``terms`` is empty.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Add, Full
    >>> generator = Add([Full(1.0), 2.0])
    >>> generator
    Add(
      (terms): (
          (0): Full(value=1.0, dtype=None)
          (1): Full(value=2.0, dtype=None)
        )
    )
    >>> generator.generate((2, 3))
    tensor([[3., 3., 3.],
            [3., 3., 3.]])

    ```
    """

    def __init__(self, terms: Sequence[TensorGenerator | dict | float]) -> None:
        super().__init__()
        if not terms:
            msg = "No tensor generator. You need to specify at least one term"
            raise ValueError(msg)
        self._terms = tuple(TensorGenerator.resolve(term) for term in terms)

    def generate(
        self, size: tuple[int, ...], *, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        output = self._terms[0].generate(size, rng=rng)
        for term in self._terms[1:]:
            output = output + term.generate(size, rng=rng)
        return output


class Mul(TensorGenerator):
    r"""Implement a tensor generator that multiplies the values of
    several tensor generators.

    Args:
        factors: The factors. Each factor is a number, a tensor
            generator or the configuration of a tensor generator.

    Raises:
        ValueError: if ``factors`` is empty.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Full, Mul
    >>> generator = Mul([Full(3.0), 2.0])
    >>> generator.generate((2, 3))
    tensor([[6., 6., 6.],
            [6., 6., 6.]])

    ```
    """

    def __init__(self, factors: Sequence[TensorGenerator | dict | float]) -> None:
        super().__init__()
        if not factors:
            msg = "No tensor generator. You need to specify at least one factor"
            raise ValueError(msg)
        self._factors = tuple(TensorGenerator.resolve(factor) for factor in factors)

    def generate(
        self, size: tuple[int, ...], *, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        output = self._factors[0].generate(size, rng=rng)
        for factor in self._factors[1:]:
            output = output * factor.generate(size, rng=rng)
        return output


class Sub(TensorGenerator):
    r"""Implement a tensor generator that computes ``left - right``.

    Args:
        left: A number, a tensor generator or its configuration.
        right: A number, a tensor generator or its configuration.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Full, Sub
    >>> Sub(Full(3.0), 2.0).generate((2, 3))
    tensor([[1., 1., 1.],
            [1., 1., 1.]])

    ```
    """

    def __init__(
        self,
        left: TensorGenerator | dict | float,
        right: TensorGenerator | dict | float,
    ) -> None:
        super().__init__()
        self._left = TensorGenerator.resolve(left)
        self._right = TensorGenerator.resolve(right)

    def generate(
        self, size: tuple[int, ...], *, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        left = self._left.generate(size, rng=rng)
        return left - self._right.generate(size, rng=rng)


class Div(TensorGenerator):
    r"""Implement a tensor generator that computes ``left / right``.

    Args:
        left: A number, a tensor generator or its configuration.
        right: A number, a tensor generator or its configuration.
        rounding_mode: The rounding mode of ``torch.div``: ``None``,
            ``"trunc"`` or ``"floor"``.

    Raises:
        ValueError: if ``rounding_mode`` is not valid.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Div, Full
    >>> Div(Full(3.0), 2.0).generate((2, 3))
    tensor([[1.5000, 1.5000, 1.5000],
            [1.5000, 1.5000, 1.5000]])

    ```
    """

    def __init__(
        self,
        left: TensorGenerator | dict | float,
        right: TensorGenerator | dict | float,
        rounding_mode: str | None = None,
    ) -> None:
        super().__init__()
        self._left = TensorGenerator.resolve(left)
        self._right = TensorGenerator.resolve(right)
        if rounding_mode not in (None, "trunc", "floor"):
            msg = f"Incorrect rounding_mode: {rounding_mode}. Expected None, 'trunc' or 'floor'"
            raise ValueError(msg)
        self._rounding_mode = rounding_mode

    def generate(
        self, size: tuple[int, ...], *, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        left = self._left.generate(size, rng=rng)
        right = self._right.generate(size, rng=rng)
        return torch.div(left, right, rounding_mode=self._rounding_mode)


class Fmod(TensorGenerator):
    r"""Implement a tensor generator that computes the remainder of
    ``left / right`` with the sign of ``left`` (``torch.fmod``).

    Args:
        left: A number, a tensor generator or its configuration.
        right: A number, a tensor generator or its configuration.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Fmod, Full
    >>> Fmod(Full(5.0), 2.0).generate((2, 3))
    tensor([[1., 1., 1.],
            [1., 1., 1.]])

    ```
    """

    def __init__(
        self,
        left: TensorGenerator | dict | float,
        right: TensorGenerator | dict | float,
    ) -> None:
        super().__init__()
        self._left = TensorGenerator.resolve(left)
        self._right = TensorGenerator.resolve(right)

    def generate(
        self, size: tuple[int, ...], *, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        left = self._left.generate(size, rng=rng)
        return left.fmod(self._right.generate(size, rng=rng))
