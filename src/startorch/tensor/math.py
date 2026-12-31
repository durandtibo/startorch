r"""Contain the tensor generators that combine tensor generators."""

from __future__ import annotations

from coola.validation import validate_in, validate_not_empty

__all__ = ["Add", "Div", "Fmod", "Mul", "Sub"]

import functools
import operator
from typing import TYPE_CHECKING

import torch

from startorch.core.generator import Generator, generate_tensor
from startorch.core.rng import split

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from startorch.utils.typing import Size


class _ReduceGenerator(Generator):
    r"""Define the base class of the generators that combine a list of
    operands with one operator, from left to right.

    Args:
        operands: The generators of the operands. It cannot be empty.
        op: The operator, which takes two tensors.
    """

    def __init__(
        self,
        operands: Sequence[Generator],
        op: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> None:
        super().__init__()
        self._operands = operands
        self._op = op

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        streams = split(rng, [str(i) for i in range(len(self._operands))])
        output = generate_tensor(self._operands[0], size, rng=streams["0"])
        for i, operand in enumerate(self._operands[1:], start=1):
            output = self._op(output, generate_tensor(operand, size, rng=streams[str(i)]))
        return output


class Add(_ReduceGenerator):
    r"""Implement a tensor generator that adds the values of several
    tensor generators.

    Args:
        terms: The terms. Each term is a number, a tensor generator or
            the configuration of a tensor generator.

    Raises:
        TypeError: if a term does not give a tensor generator.
        ValueError: if ``terms`` is empty.

    Example usage:

    ```pycon

    >>> from startorch.core import Full

    >>> from startorch.tensor import Add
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

    def __init__(self, terms: Sequence[Generator | dict | float]) -> None:
        validate_not_empty(terms, name="terms")
        self._terms = tuple(Generator.resolve_tensor(term) for term in terms)
        super().__init__(self._terms, operator.add)


class Mul(_ReduceGenerator):
    r"""Implement a tensor generator that multiplies the values of
    several tensor generators.

    Args:
        factors: The factors. Each factor is a number, a tensor
            generator or the configuration of a tensor generator.

    Raises:
        TypeError: if a factor does not give a tensor generator.
        ValueError: if ``factors`` is empty.

    Example usage:

    ```pycon

    >>> from startorch.core import Full
    >>> from startorch.tensor import Mul
    >>> generator = Mul([Full(3.0), 2.0])
    >>> generator.generate((2, 3))
    tensor([[6., 6., 6.],
            [6., 6., 6.]])

    ```
    """

    def __init__(self, factors: Sequence[Generator | dict | float]) -> None:
        validate_not_empty(factors, name="factors")
        self._factors = tuple(Generator.resolve_tensor(factor) for factor in factors)
        super().__init__(self._factors, operator.mul)


class Sub(_ReduceGenerator):
    r"""Implement a tensor generator that computes ``left - right``.

    Args:
        left: A number, a tensor generator or its configuration.
        right: A number, a tensor generator or its configuration.

    Raises:
        TypeError: if ``left`` or ``right`` does not give a tensor
            generator.

    Example usage:

    ```pycon

    >>> from startorch.core import Full
    >>> from startorch.tensor import Sub
    >>> Sub(Full(3.0), 2.0).generate((2, 3))
    tensor([[1., 1., 1.],
            [1., 1., 1.]])

    ```
    """

    def __init__(
        self,
        left: Generator | dict | float,
        right: Generator | dict | float,
    ) -> None:
        self._left = Generator.resolve_tensor(left)
        self._right = Generator.resolve_tensor(right)
        super().__init__((self._left, self._right), operator.sub)


class Div(_ReduceGenerator):
    r"""Implement a tensor generator that computes ``left / right``.

    Args:
        left: A number, a tensor generator or its configuration.
        right: A number, a tensor generator or its configuration.
        rounding_mode: The rounding mode of ``torch.div``: ``None``,
            ``"trunc"`` or ``"floor"``.

    Raises:
        TypeError: if ``left`` or ``right`` does not give a tensor
            generator.
        ValueError: if ``rounding_mode`` is not valid.

    Example usage:

    ```pycon

    >>> from startorch.core import Full

    >>> from startorch.tensor import Div
    >>> Div(Full(3.0), 2.0).generate((2, 3))
    tensor([[1.5000, 1.5000, 1.5000],
            [1.5000, 1.5000, 1.5000]])

    ```
    """

    def __init__(
        self,
        left: Generator | dict | float,
        right: Generator | dict | float,
        *,
        rounding_mode: str | None = None,
    ) -> None:
        self._left = Generator.resolve_tensor(left)
        self._right = Generator.resolve_tensor(right)
        validate_in(rounding_mode, (None, "trunc", "floor"), name="rounding_mode")
        self._rounding_mode = rounding_mode
        super().__init__(
            (self._left, self._right), functools.partial(torch.div, rounding_mode=rounding_mode)
        )


class Fmod(_ReduceGenerator):
    r"""Implement a tensor generator that computes the remainder of
    ``left / right`` with the sign of ``left`` (``torch.fmod``).

    Args:
        left: A number, a tensor generator or its configuration.
        right: A number, a tensor generator or its configuration.

    Raises:
        TypeError: if ``left`` or ``right`` does not give a tensor
            generator.

    Example usage:

    ```pycon

    >>> from startorch.core import Full

    >>> from startorch.tensor import Fmod
    >>> Fmod(Full(5.0), 2.0).generate((2, 3))
    tensor([[1., 1., 1.],
            [1., 1., 1.]])

    ```
    """

    def __init__(
        self,
        left: Generator | dict | float,
        right: Generator | dict | float,
    ) -> None:
        self._left = Generator.resolve_tensor(left)
        self._right = Generator.resolve_tensor(right)
        super().__init__((self._left, self._right), torch.fmod)
