r"""Contain the copy, reverse and sorting tasks."""

from __future__ import annotations

__all__ = ["Copy", "CopyTokens", "Reverse", "SortTask"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_ge, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.datasets.base import DatasetModel
from startorch.datasets.sequence.utils import TokenOp, check_length, draw_lengths
from startorch.laws import Integer, Uniform
from startorch.ops import Cast, Select
from startorch.utils.mask import make_mask

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


# the tokens that are not symbols
_BLANK = 0
_DELIMITER = 1
_NUM_SPECIAL = 2


class CopyTokens(TokenOp):
    r"""Implement the operation that makes the input, the target and the
    padding mask of the copy tasks.

    The inputs are the symbols, of shape ``(num_examples, length)``, and
    values uniform in ``[0, 1)`` of the same shape, whose first column
    gives the number of symbols of each sequence. The output has the
    shape ``(num_examples, length, 3)``: input, target and mask.

    Args:
        num_symbols: The number of symbols.
        min_length: ``None`` or the minimum number of symbols.
        answer: The order of the symbols of the target: ``'copy'``,
            ``'reverse'`` or ``'sort'``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.copy import CopyTokens
    >>> op = CopyTokens(num_symbols=8, min_length=None, answer="reverse")
    >>> op.apply(torch.tensor([[5, 6, 7]]), torch.zeros(1, 3))[..., 1]
    tensor([[0, 0, 5]])

    ```
    """

    num_inputs: ClassVar[int | None] = 2

    def __init__(self, *, num_symbols: int, min_length: int | None, answer: str) -> None:
        super().__init__(num_columns=3, num_tokens=num_symbols + _NUM_SPECIAL)
        self._num_symbols = num_symbols
        self._min_length = min_length
        self._answer = answer

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        symbols, fraction = inputs
        batch_size, length = symbols.shape
        check_length(length, 2 * (self._min_length or 1) + 1)
        max_length = (length - 1) // 2
        min_length = max_length if self._min_length is None else self._min_length
        symbols = symbols[:, :max_length]
        lengths = draw_lengths(fraction[:, 0], min_length, max_length).unsqueeze(1)
        steps = torch.arange(length, device=symbols.device).expand(batch_size, length)
        padded = torch.nn.functional.pad(symbols, (0, length - max_length), value=_BLANK)
        tokens = torch.where(steps < lengths, padded, _BLANK)
        tokens = torch.where(steps == lengths, _DELIMITER, tokens)
        answer = torch.nn.functional.pad(
            self._make_answer(symbols, lengths), (0, length - max_length), value=_BLANK
        )
        # the step of the symbol to give at each step
        source = steps - lengths - 1
        repeated = (source >= 0) & (source < lengths)
        target = torch.where(repeated, answer.gather(1, source.clamp(min=0)), _BLANK)
        mask = make_mask(2 * lengths.squeeze(1) + 1, length).long()
        return torch.stack([tokens, target, mask], dim=-1)

    def _make_answer(self, symbols: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        r"""Make the symbols that the model has to give.

        Args:
            symbols: The symbols, of shape ``(batch_size, max_length)``.
            lengths: The number of symbols of each sequence, of shape
                ``(batch_size, 1)``.

        Returns:
            The answer, of the shape of ``symbols``. Only the first
                ``lengths`` values of a row are used.
        """
        steps = torch.arange(symbols.shape[1], device=symbols.device)
        if self._answer == "reverse":
            return symbols.gather(1, (lengths - 1 - steps).clamp(min=0))
        if self._answer == "sort":
            # the unused symbols are sorted after all the others
            return symbols.masked_fill(steps >= lengths, self._num_tokens).sort(dim=1).values
        return symbols


class Copy(DatasetModel):
    r"""Implement the copy task: a model reads symbols, then a delimiter,
    and has to repeat the symbols.

    A sequence of ``n`` symbols uses ``2n + 1`` steps:

    - ``input`` is the symbols, the delimiter, then ``n`` blanks;
    - ``target`` is ``n + 1`` blanks, then the symbols.

    The token 0 is the blank, the token 1 is the delimiter and the
    symbols are uniform in ``[2, num_symbols + 2)``. A batch needs
    ``length >= 3``, and ``n`` is at most ``(length - 1) // 2``. The
    steps after the sequence are blanks.

    Args:
        num_symbols: The number of symbols, at least 1.
        min_length: ``None`` means that all the sequences have the
            largest number of symbols. Otherwise ``n`` is uniform
            between ``min_length`` and the largest number for each
            sequence, and the padding mask ``mask``, ``True`` on the
            ``2n + 1`` steps of the sequence, is added.

    Raises:
        TypeError: if ``num_symbols`` or ``min_length`` is not an
            integer.
        ValueError: if ``num_symbols`` or ``min_length`` is lower than
            1, or at sampling if ``length`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import Copy
    >>> Copy(num_symbols=8).sample(2, sizes={"time": 7}, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    _answer: ClassVar[str] = "copy"

    roles: ClassVar[Mapping[str, str]] = {ct.TIME_MASK: "input"}

    def __init__(self, *, num_symbols: int = 8, min_length: int | None = None) -> None:
        validate_int(num_symbols, name="num_symbols")
        validate_ge(num_symbols, 1, name="num_symbols")
        if min_length is not None:
            validate_int(min_length, name="min_length")
            validate_ge(min_length, 1, name="min_length")
            min_length = int(min_length)
        super().__init__(num_symbols=int(num_symbols), min_length=min_length)

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_symbols, min_length = self._args["num_symbols"], self._args["min_length"]
        op = CopyTokens(num_symbols=num_symbols, min_length=min_length, answer=self._answer)
        variables = {
            "symbols": Integer(_NUM_SPECIAL, num_symbols + _NUM_SPECIAL, axes="time"),
            "fraction": Uniform(axes="time"),
            "tokens": op("symbols", "fraction"),
            ct.INPUT: Select(0)("tokens"),
            ct.TARGET: Select(1)("tokens"),
        }
        outputs = [ct.INPUT, ct.TARGET]
        if min_length is not None:
            variables[ct.TIME_MASK] = Cast("bool")(Select(2)("tokens"))
            outputs.append(ct.TIME_MASK)
        return variables, outputs


class Reverse(Copy):
    r"""Implement the reverse task: a model reads symbols, then a
    delimiter, and has to give the symbols from the last one to the
    first one.

    The sequences and the tokens are those of ``Copy``, with the symbols
    of the target in reverse order.

    Args:
        num_symbols: The number of symbols, at least 1.
        min_length: ``None`` or the minimum number of symbols of a
            sequence, as for ``Copy``.

    Raises:
        TypeError: if ``num_symbols`` or ``min_length`` is not an
            integer.
        ValueError: if ``num_symbols`` or ``min_length`` is lower than
            1, or at sampling if ``length`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import Reverse
    >>> Reverse(num_symbols=8).sample(2, sizes={"time": 7}, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    _answer: ClassVar[str] = "reverse"


class SortTask(Copy):
    r"""Implement the sorting task: a model reads symbols, then a
    delimiter, and has to give the symbols in increasing order.

    The sequences and the tokens are those of ``Copy``, with the symbols
    of the target sorted.

    Args:
        num_symbols: The number of symbols, at least 1.
        min_length: ``None`` or the minimum number of symbols of a
            sequence, as for ``Copy``.

    Raises:
        TypeError: if ``num_symbols`` or ``min_length`` is not an
            integer.
        ValueError: if ``num_symbols`` or ``min_length`` is lower than
            1, or at sampling if ``length`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import SortTask
    >>> SortTask(num_symbols=8).sample(2, sizes={"time": 7}, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    _answer: ClassVar[str] = "sort"
