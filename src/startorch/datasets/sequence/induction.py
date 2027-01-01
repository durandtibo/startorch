r"""Contain the task of the induction heads."""

from __future__ import annotations

__all__ = ["InductionHeads", "InductionTokens"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_ge, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.datasets.base import DatasetModel
from startorch.datasets.sequence.utils import TokenOp
from startorch.laws import Uniform
from startorch.ops import Select
from startorch.temporal import Arange

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.stream import Stream


class InductionTokens(TokenOp):
    r"""Implement the operation that makes the input and the target of a
    repeated block of distinct symbols.

    The inputs are the time steps, of shape ``(num_examples, length)``,
    and values uniform in ``[0, 1)`` repeated over time, of shape
    ``(num_examples, length, num_symbols)``, which give the symbols of the
    block. The output has the shape ``(num_examples, length, 2)``: input
    and target.

    Args:
        num_symbols: The number of symbols.
        period: The length of the block, at most ``num_symbols``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.induction import InductionTokens
    >>> op = InductionTokens(num_symbols=3, period=2)
    >>> keys = torch.tensor([[[0.2, 0.9, 0.1]]]).expand(1, 5, 3)
    >>> op.apply(torch.arange(5).view(1, 5), keys)
    tensor([[[3, 0],
             [1, 0],
             [3, 1],
             [1, 3],
             [3, 1]]])

    ```
    """

    num_inputs: ClassVar[int | None] = 2

    def __init__(self, *, num_symbols: int, period: int) -> None:
        super().__init__(num_columns=2, num_tokens=num_symbols + 1)
        self._num_symbols = num_symbols
        self._period = period

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        steps, keys = inputs
        if not steps.shape[1]:
            # there is no key to read
            return steps.new_empty((*steps.shape, 2))
        # distinct symbols: the first ones of a random order
        block = keys[:, 0].argsort(dim=1)[:, : self._period] + 1
        tokens = block.gather(1, steps % self._period)
        following = block.gather(1, (steps + 1) % self._period)
        # a symbol has a known successor from its second occurrence
        target = following.masked_fill(steps < self._period, 0)
        return torch.stack([tokens, target], dim=-1)


class InductionHeads(DatasetModel):
    r"""Implement the task that induction heads solve: predict the symbol
    that followed the last occurrence of the current symbol.

    ``input`` is a block of ``period`` distinct random symbols, repeated.
    ``target`` is the next symbol, at the steps whose symbol has already
    been seen, and blanks during the first block. The token 0 is the blank
    and the symbols are ``1 .. num_symbols``.

    Args:
        num_symbols: The number of symbols, at least ``period``.
        period: The length of the block, at least 1.

    Raises:
        TypeError: if an argument is not an integer.
        ValueError: if an argument is not in its range.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import InductionHeads
    >>> InductionHeads(period=4).sample(2, length=10, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    def __init__(self, *, num_symbols: int = 32, period: int = 8) -> None:
        validate_int(period, name="period")
        validate_ge(period, 1, name="period")
        validate_int(num_symbols, name="num_symbols")
        validate_ge(num_symbols, period, name="num_symbols")
        super().__init__(num_symbols=int(num_symbols), period=int(period))

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_symbols = self._args["num_symbols"]
        op = InductionTokens(num_symbols=num_symbols, period=self._args["period"])
        variables = {
            "steps": Arange(),
            "keys": Uniform(shape=(num_symbols,)),
            "tokens": op("steps", "keys"),
            ct.INPUT: Select(0)("tokens"),
            ct.TARGET: Select(1)("tokens"),
        }
        return variables, [ct.INPUT, ct.TARGET]
