r"""Contain the example generator of the addition of numbers written as
digits."""

from __future__ import annotations

__all__ = ["Arithmetic"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_ge, validate_int

from startorch import constants as ct
from startorch.core.field import Field
from startorch.core.generator import Generator
from startorch.utils.mask import make_mask

if TYPE_CHECKING:
    from startorch.core.stream import Stream
    from startorch.utils.typing import Size

# the digit d is the token d + 1
_BLANK = 0
_PLUS = 11
_EQUALS = 12


class Arithmetic(Generator):
    r"""Implement the example generator of the addition of two numbers
    written as digits.

    A problem of two numbers of ``n`` digits uses ``3n + 3`` steps:

    - ``input`` is the first number, ``+``, the second number, ``=``, then
      ``n + 1`` blanks;
    - ``target`` is ``2n + 2`` blanks, then the ``n + 1`` digits of the
      sum.

    The numbers are written with the most significant digit first, and
    the digits are uniform, so a number can start with zeros. The token
    0 is the blank, the digit ``d`` is the token ``d + 1``, 11 is ``+`` and
    12 is ``=``. ``size`` is ``(batch_size, seq_len)`` with
    ``seq_len >= 6``, and ``n`` is at most ``(seq_len - 3) // 3``. The steps
    after the problem are blanks.

    Args:
        min_digits: ``None`` means that all the numbers have the largest
            number of digits. Otherwise ``n`` is uniform between
            ``min_digits`` and the largest number for each problem, and
            the padding mask ``mask``, ``True`` on the ``3n + 3`` steps of
            the problem, is added.

    Raises:
        TypeError: if ``min_digits`` is not an integer.
        ValueError: if ``min_digits`` is lower than 1, or at generation
            if ``size`` does not have 2 dimensions or ``seq_len`` is too
            short.

    Example usage:

    ```pycon

    >>> from startorch.example.task import Arithmetic
    >>> Arithmetic().generate((2, 9))
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    min_ndim = 2
    max_ndim = 2

    def __init__(self, *, min_digits: int | None = None) -> None:
        super().__init__()
        if min_digits is not None:
            validate_int(min_digits, name="min_digits")
            validate_ge(min_digits, 1, name="min_digits")
            min_digits = int(min_digits)
        self._min_digits = min_digits
        field = Field("int", (), time=True)
        self.spec = {ct.INPUT: field, ct.TARGET: field}
        if self._min_digits is not None:
            self.spec[ct.MASK] = Field("bool", (), time=True)

    def _generate(
        self, size: Size, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        batch_size, seq_len = size
        max_digits = (seq_len - 3) // 3
        min_digits = max_digits if self._min_digits is None else self._min_digits
        if not 1 <= min_digits <= max_digits:
            required = 3 * (self._min_digits or 1) + 3
            msg = f"`seq_len` has to be at least {required} (received {seq_len})"
            raise ValueError(msg)
        digits = torch.randint(
            10,
            (2, batch_size, max_digits),
            generator=stream.child("digits").torch(device),
            device=device,
        )
        if self._min_digits is None:
            lengths = torch.full((batch_size,), max_digits, device=device)
        else:
            lengths = torch.randint(
                min_digits,
                max_digits + 1,
                (batch_size,),
                generator=stream.child("lengths").torch(device),
                device=device,
            )
        data = _make_addition(digits[0], digits[1], lengths, seq_len)
        if self._min_digits is not None:
            data[ct.MASK] = make_mask(3 * lengths + 3, seq_len)
        return data


def _make_addition(
    first: torch.Tensor, second: torch.Tensor, lengths: torch.Tensor, seq_len: int
) -> dict[str, torch.Tensor]:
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
        The ``input`` and ``target`` tensors, of shape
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
    return {ct.INPUT: inputs, ct.TARGET: torch.where(inside, token, _BLANK)}
