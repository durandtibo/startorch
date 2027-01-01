r"""Contain the task of the recognition of palindromes."""

from __future__ import annotations

__all__ = ["PalindromeTokens", "Palindromes"]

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
from startorch.datasets.sequence.utils import TokenOp, check_length, draw_lengths
from startorch.laws import Integer, Uniform
from startorch.ops import Select

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.stream import Stream


class PalindromeTokens(TokenOp):
    r"""Implement the operation that makes the input and the target of the
    recognition of palindromes.

    The inputs are symbols in ``[0, num_symbols)``, of shape
    ``(num_examples, length)``, and values uniform in ``[0, 1)`` repeated
    over time, of shape ``(num_examples, length, 3)``: whether the string
    is a palindrome, the position of the symbol that is changed if it is
    not, and the change. The output has the shape
    ``(num_examples, length, 2)``: input and target.

    Args:
        num_symbols: The number of symbols.
        prob: The probability of a palindrome.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.palindrome import PalindromeTokens
    >>> op = PalindromeTokens(num_symbols=3, prob=1.0)
    >>> op.apply(torch.tensor([[0, 2, 1, 1]]), torch.zeros(1, 4, 3))
    tensor([[[1, 0],
             [3, 0],
             [3, 0],
             [1, 2]]])

    ```
    """

    num_inputs: ClassVar[int | None] = 2

    def __init__(self, *, num_symbols: int, prob: float) -> None:
        super().__init__(num_columns=2, num_tokens=num_symbols + 1)
        self._num_symbols = num_symbols
        self._prob = prob

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        symbols, uniform = inputs
        length = symbols.shape[1]
        check_length(length, 2)
        palindrome = uniform[:, 0, 0] < self._prob
        steps = torch.arange(length, device=symbols.device)
        tokens = symbols.gather(1, torch.minimum(steps, length - 1 - steps).expand_as(symbols))
        # change one symbol of the first half, which breaks the symmetry
        position = draw_lengths(uniform[:, 0, 1], 0, length // 2 - 1)
        shift = draw_lengths(uniform[:, 0, 2], 1, self._num_symbols - 1)
        changed = (steps == position.unsqueeze(1)) & ~palindrome.unsqueeze(1)
        tokens = torch.where(changed, (tokens + shift.unsqueeze(1)) % self._num_symbols, tokens)
        target = symbols.new_zeros(symbols.shape)
        target[:, -1] = palindrome.long() + 1
        return torch.stack([tokens + 1, target], dim=-1)


class Palindromes(DatasetModel):
    r"""Implement the recognition of palindromes.

    ``input`` is a string of ``length`` symbols. ``target`` is blanks,
    except at the last step, where it is 2 if the string is a palindrome
    and 1 otherwise. A string that is not a palindrome differs from one by
    a single symbol.

    The token 0 is the blank and the symbols are ``1 .. num_symbols``. A
    batch needs ``length >= 2``.

    Args:
        num_symbols: The number of symbols, at least 2.
        prob: The probability of a palindrome, in ``[0, 1]``.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid, or at sampling if
            ``length`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import Palindromes
    >>> Palindromes().sample(2, length=6, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    def __init__(self, *, num_symbols: int = 8, prob: float = 0.5) -> None:
        validate_int(num_symbols, name="num_symbols")
        validate_ge(num_symbols, 2, name="num_symbols")
        validate_number(prob, name="prob")
        validate_range(prob, 0.0, 1.0, name="prob")
        super().__init__(num_symbols=int(num_symbols), prob=float(prob))

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_symbols = self._args["num_symbols"]
        op = PalindromeTokens(num_symbols=num_symbols, prob=self._args["prob"])
        variables = {
            "symbols": Integer(0, num_symbols, time=True),
            "uniform": Uniform(shape=(3,)),
            "tokens": op("symbols", "uniform"),
            ct.INPUT: Select(0)("tokens"),
            ct.TARGET: Select(1)("tokens"),
        }
        return variables, [ct.INPUT, ct.TARGET]
