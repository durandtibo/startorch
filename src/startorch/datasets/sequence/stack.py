r"""Contain the task of the operations of a stack."""

from __future__ import annotations

__all__ = ["StackOperations", "StackTokens"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import (
    validate_ge,
    validate_int,
    validate_number,
    validate_range,
)
from typing_extensions import override

from startorch import constants as ct
from startorch.datasets.base import DatasetModel
from startorch.datasets.sequence.utils import TokenOp
from startorch.laws import Integer, Uniform
from startorch.ops import Select

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.stream import Stream


class StackTokens(TokenOp):
    r"""Implement the operation that applies pushes and pops to an empty
    stack.

    The inputs are symbols in ``[0, num_symbols)`` and values uniform in
    ``[0, 1)``, both of shape ``(num_examples, length)``: a step is a push
    of its symbol if its value is lower than ``push_prob``, and a pop
    otherwise. The output has the shape ``(num_examples, length, 2)``:
    input and target.

    Args:
        num_symbols: The number of symbols.
        push_prob: The probability of a push.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.stack import StackTokens
    >>> op = StackTokens(num_symbols=2, push_prob=0.5)
    >>> op.apply(torch.tensor([[0, 1, 0, 0]]), torch.tensor([[0.0, 0.0, 0.9, 0.9]]))
    tensor([[[1, 1],
             [2, 2],
             [3, 1],
             [3, 0]]])

    ```
    """

    num_inputs: ClassVar[int | None] = 2

    def __init__(self, *, num_symbols: int, push_prob: float) -> None:
        super().__init__(num_columns=2, num_tokens=num_symbols + 2)
        self._num_symbols = num_symbols
        self._push_prob = push_prob

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        symbols, uniform = inputs
        batch_size, length = symbols.shape
        push = uniform < self._push_prob
        tokens = torch.where(push, symbols + 1, self._num_symbols + 1)
        target = symbols.new_zeros(symbols.shape)
        # the position 0 is the blank of the empty stack
        stack = symbols.new_zeros(batch_size, length + 1)
        depth = symbols.new_zeros(batch_size, 1)
        for t in range(length):
            pushed = push[:, t : t + 1]
            top = depth + pushed.long()
            stack.scatter_(
                1, top, torch.where(pushed, symbols[:, t : t + 1] + 1, stack.gather(1, top))
            )
            depth = torch.where(pushed, top, (depth - 1).clamp(min=0))
            target[:, t : t + 1] = stack.gather(1, depth)
        return torch.stack([tokens, target], dim=-1)


class StackOperations(DatasetModel):
    r"""Implement the tracking of a stack: a model reads pushes and pops
    and has to give the top of the stack after each of them.

    ``input`` is the symbol that is pushed, or the token of a pop.
    ``target`` is the symbol at the top of the stack after the step, or
    the blank if the stack is empty. The stack starts empty, and popping
    an empty stack leaves it empty.

    The token 0 is the blank, the symbols are ``1 .. num_symbols`` and
    ``num_symbols + 1`` is the pop.

    Args:
        num_symbols: The number of symbols, at least 1.
        push_prob: The probability of a push, in ``[0, 1]``.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import StackOperations
    >>> StackOperations().sample(2, length=6, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    def __init__(self, *, num_symbols: int = 8, push_prob: float = 0.6) -> None:
        validate_int(num_symbols, name="num_symbols")
        validate_ge(num_symbols, 1, name="num_symbols")
        validate_number(push_prob, name="push_prob")
        validate_range(push_prob, 0.0, 1.0, name="push_prob")
        super().__init__(num_symbols=int(num_symbols), push_prob=float(push_prob))

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_symbols = self._args["num_symbols"]
        op = StackTokens(num_symbols=num_symbols, push_prob=self._args["push_prob"])
        variables = {
            "symbols": Integer(0, num_symbols, time=True),
            "uniform": Uniform(time=True),
            "tokens": op("symbols", "uniform"),
            ct.INPUT: Select(0)("tokens"),
            ct.TARGET: Select(1)("tokens"),
        }
        return variables, [ct.INPUT, ct.TARGET]
