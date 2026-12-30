r"""Contain the tensor generators that combine tensor generators."""

from __future__ import annotations

from coola.validation import validate_in, validate_not_empty

__all__ = ["Add", "Div", "Fmod", "Mul", "Sub"]

import functools
import operator
from typing import TYPE_CHECKING

import torch

from startorch.tensor.base import TensorGenerator

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from startorch.utils.typing import Size


class _ReduceGenerator(TensorGenerator):
    r"""Define the base class of the generators that combine a list of
    operands with one operator, from left to right.

    Args:
        operands: The generators of the operands. It cannot be empty.
        op: The operator, which takes two tensors.
    """

    def __init__(
        self,
        operands: Sequence[TensorGenerator],
        op: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> None:
        super().__init__()
        self._operands = operands
        self._op = op

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        output = self._operands[0].generate(size, rng=rng)
        for operand in self._operands[1:]:
            output = self._op(output, operand.generate(size, rng=rng))
        return output


class _BinaryGenerator(TensorGenerator):
    r"""Define the base class of the generators that combine two operands
    with one operator.

    Args:
        left: The generator of the left operand, sampled first.
        right: The generator of the right operand.
        op: The operator, which takes two tensors.
    """

    def __init__(
        self,
        left: TensorGenerator,
        right: TensorGenerator,
        op: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> None:
        super().__init__()
        self._left = left
        self._right = right
        self._op = op

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        left = self._left.generate(size, rng=rng)
        return self._op(left, self._right.generate(size, rng=rng))


class Add(_ReduceGenerator):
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
        validate_not_empty(terms, name="terms")
        self._terms = tuple(TensorGenerator.resolve(term) for term in terms)
        super().__init__(self._terms, operator.add)


class Mul(_ReduceGenerator):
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
        validate_not_empty(factors, name="factors")
        self._factors = tuple(TensorGenerator.resolve(factor) for factor in factors)
        super().__init__(self._factors, operator.mul)


class Sub(_BinaryGenerator):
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
        self._left = TensorGenerator.resolve(left)
        self._right = TensorGenerator.resolve(right)
        super().__init__(self._left, self._right, operator.sub)


class Div(_BinaryGenerator):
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
        *,
        rounding_mode: str | None = None,
    ) -> None:
        self._left = TensorGenerator.resolve(left)
        self._right = TensorGenerator.resolve(right)
        validate_in(rounding_mode, (None, "trunc", "floor"), name="rounding_mode")
        self._rounding_mode = rounding_mode
        super().__init__(
            self._left, self._right, functools.partial(torch.div, rounding_mode=rounding_mode)
        )


class Fmod(_BinaryGenerator):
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
        self._left = TensorGenerator.resolve(left)
        self._right = TensorGenerator.resolve(right)
        super().__init__(self._left, self._right, torch.fmod)
