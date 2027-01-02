r"""Contain the task of the addition of numbers written as digits."""

from __future__ import annotations

__all__ = ["AdditionTokens", "Arithmetic"]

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


# the digit d is the token d + 1
_BLANK = 0
_PLUS = 11
_EQUALS = 12


class AdditionTokens(TokenOp):
    r"""Implement the operation that makes the input, the target and the
    padding mask of additions.

    The inputs are the digits of the two numbers, of shape
    ``(num_examples, length, 2)``, the least significant first, and
    values uniform in ``[0, 1)`` of shape ``(num_examples, length)``,
    whose first column gives the number of digits of each problem. The
    output has the shape ``(num_examples, length, 3)``: input, target
    and mask.

    Args:
        min_digits: ``None`` or the minimum number of digits.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.arithmetic import AdditionTokens
    >>> digits = torch.zeros(1, 6, 2, dtype=torch.long)
    >>> AdditionTokens(min_digits=None).apply(digits, torch.zeros(1, 6))[..., 0]
    tensor([[ 1, 11,  1, 12,  0,  0]])

    ```
    """

    num_inputs: ClassVar[int | None] = 2

    def __init__(self, *, min_digits: int | None) -> None:
        super().__init__(num_columns=3, num_tokens=_EQUALS + 1)
        self._min_digits = min_digits

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        digits, fraction = inputs
        length = digits.shape[1]
        check_length(length, 3 * (self._min_digits or 1) + 3)
        max_digits = (length - 3) // 3
        min_digits = max_digits if self._min_digits is None else self._min_digits
        lengths = draw_lengths(fraction[:, 0], min_digits, max_digits)
        first, second = digits[:, :max_digits].unbind(dim=-1)
        tokens, target = _make_addition(first, second, lengths, length)
        mask = make_mask(3 * lengths + 3, length).long()
        return torch.stack([tokens, target, mask], dim=-1)


def _make_addition(
    first: torch.Tensor, second: torch.Tensor, lengths: torch.Tensor, seq_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Make the input and the target of additions.

    Args:
        first: The digits of the first numbers, the least significant
            first, of shape ``(batch_size, max_digits)``. Only the first
            ``lengths`` digits of a row are used.
        second: The digits of the second numbers, like ``first``.
        lengths: The number of digits of each problem, of shape
            ``(batch_size,)``, in ``[1, max_digits]``.
        seq_len: The number of time steps, at least
            ``3 * max_digits + 3``.

    Returns:
        The input and target tensors, of shape
            ``(batch_size, seq_len)``.
    """
    batch_size, max_digits = first.shape
    lengths = lengths.unsqueeze(1)
    used = torch.arange(max_digits, device=first.device) < lengths
    # one more digit for the last carry
    total = first.new_zeros(batch_size, max_digits + 1)
    total[:, :max_digits] = torch.where(used, first + second, 0)
    for i in range(max_digits):
        total[:, i + 1] += total[:, i] // 10
        total[:, i] %= 10

    steps = torch.arange(seq_len, device=first.device).expand(batch_size, seq_len)
    inputs = torch.zeros_like(steps)
    for start, number in ((0, first), (lengths + 1, second)):
        # the position of the digit written at each step
        position = lengths - 1 - (steps - start)
        inside = (position >= 0) & (position < lengths)
        token = number.gather(1, position.clamp(0, max_digits - 1)) + 1
        inputs = torch.where(inside, token, inputs)
    inputs = torch.where(steps == lengths, _PLUS, inputs)
    inputs = torch.where(steps == 2 * lengths + 1, _EQUALS, inputs)
    position = lengths - (steps - (2 * lengths + 2))
    inside = (position >= 0) & (position <= lengths)
    token = total.gather(1, position.clamp(0, max_digits)) + 1
    return inputs, torch.where(inside, token, _BLANK)


class Arithmetic(DatasetModel):
    r"""Implement the addition of two numbers written as digits.

    A problem of two numbers of ``n`` digits uses ``3n + 3`` steps:

    - ``input`` is the first number, ``+``, the second number, ``=``, then
      ``n + 1`` blanks;
    - ``target`` is ``2n + 2`` blanks, then the ``n + 1`` digits of the
      sum.

    The numbers are written with the most significant digit first, and
    the digits are uniform, so a number can start with zeros. The token
    0 is the blank, the digit ``d`` is the token ``d + 1``, 11 is ``+`` and
    12 is ``=``. A batch needs ``length >= 6``, and ``n`` is at most
    ``(length - 3) // 3``. The steps after the problem are blanks.

    Args:
        min_digits: ``None`` means that all the numbers have the largest
            number of digits. Otherwise ``n`` is uniform between
            ``min_digits`` and the largest number for each problem, and
            the padding mask ``mask``, ``True`` on the ``3n + 3`` steps of
            the problem, is added.

    Raises:
        TypeError: if ``min_digits`` is not an integer.
        ValueError: if ``min_digits`` is lower than 1, or at sampling if
            ``length`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import Arithmetic
    >>> Arithmetic().sample(2, sizes={"time": 9}, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {ct.TIME_MASK: "input"}

    def __init__(self, *, min_digits: int | None = None) -> None:
        if min_digits is not None:
            validate_int(min_digits, name="min_digits")
            validate_ge(min_digits, 1, name="min_digits")
            min_digits = int(min_digits)
        super().__init__(min_digits=min_digits)

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        min_digits = self._args["min_digits"]
        variables = {
            "digits": Integer(0, 10, shape=(2,), axes="time"),
            "fraction": Uniform(axes="time"),
            "tokens": AdditionTokens(min_digits=min_digits)("digits", "fraction"),
            ct.INPUT: Select(0)("tokens"),
            ct.TARGET: Select(1)("tokens"),
        }
        outputs = [ct.INPUT, ct.TARGET]
        if min_digits is not None:
            variables[ct.TIME_MASK] = Cast("bool")(Select(2)("tokens"))
            outputs.append(ct.TIME_MASK)
        return variables, outputs
