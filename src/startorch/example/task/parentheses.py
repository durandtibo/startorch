r"""Contain the example generator of balanced strings of brackets (Dyck
languages)."""

from __future__ import annotations

__all__ = ["Parentheses"]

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


class Parentheses(Generator):
    r"""Implement an example generator of balanced strings of brackets
    (Dyck languages).

    ``input`` is a balanced string. ``target`` is, at each step, the
    closing bracket expected after reading the input up to this step:
    the one of the last bracket that is still open, or 0 if all the
    brackets are closed.

    The token 0 is the blank, the opening brackets are
    ``1 .. num_types`` and the closing bracket of the opening bracket
    ``i`` is ``i + num_types``. A string of ``n`` pairs is uniform over
    the balanced arrangements of ``n`` pairs, and the type of each pair
    is uniform. ``size`` is ``(batch_size, seq_len)`` with
    ``seq_len >= 2``, and ``n`` is at most ``seq_len // 2``. The steps
    after the string are blanks.

    Args:
        num_types: The number of types of brackets, at least 1.
        min_pairs: ``None`` means that all the strings have the largest
            number of pairs. Otherwise ``n`` is uniform between
            ``min_pairs`` and the largest number for each string, and
            the padding mask ``mask``, ``True`` on the ``2n`` steps of
            the string, is added.

    Raises:
        TypeError: if ``num_types`` or ``min_pairs`` is not an integer.
        ValueError: if ``num_types`` or ``min_pairs`` is lower than 1,
            or at generation if ``size`` does not have 2 dimensions or
            ``seq_len`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.example.task import Parentheses
    >>> Parentheses(num_types=2).generate((2, 6))
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    min_ndim = 2
    max_ndim = 2

    def __init__(self, *, num_types: int = 2, min_pairs: int | None = None) -> None:
        super().__init__()
        validate_int(num_types, name="num_types")
        validate_ge(num_types, 1, name="num_types")
        self._num_types = int(num_types)
        if min_pairs is not None:
            validate_int(min_pairs, name="min_pairs")
            validate_ge(min_pairs, 1, name="min_pairs")
            min_pairs = int(min_pairs)
        self._min_pairs = min_pairs
        field = Field("int", (), time=True)
        self.spec = {ct.INPUT: field, ct.TARGET: field}
        if self._min_pairs is not None:
            self.spec[ct.MASK] = Field("bool", (), time=True)

    def _generate(
        self, size: Size, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        batch_size, seq_len = size
        max_pairs = seq_len // 2
        min_pairs = max_pairs if self._min_pairs is None else self._min_pairs
        if not 1 <= min_pairs <= max_pairs:
            required = 2 * (self._min_pairs or 1)
            msg = f"`seq_len` has to be at least {required} (received {seq_len})"
            raise ValueError(msg)
        if self._min_pairs is None:
            pairs = torch.full((batch_size,), max_pairs, device=device)
        else:
            pairs = torch.randint(
                min_pairs,
                max_pairs + 1,
                (batch_size,),
                generator=stream.child("lengths").torch(device),
                device=device,
            )
        keys = torch.rand(
            batch_size,
            2 * max_pairs + 1,
            generator=stream.child("brackets").torch(device),
            device=device,
        )
        brackets = _make_brackets(keys, pairs)
        types = torch.randint(
            self._num_types,
            (batch_size, 2 * max_pairs),
            generator=stream.child("types").torch(device),
            device=device,
        )
        data = _make_dyck_tokens(brackets, types, self._num_types, seq_len)
        if self._min_pairs is not None:
            data[ct.MASK] = make_mask(2 * pairs, seq_len)
        return data


def _make_brackets(keys: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    r"""Make uniform balanced arrangements of brackets with the cycle
    lemma.

    A random arrangement of ``n`` opening and ``n + 1`` closing
    brackets has exactly one rotation that is a balanced string followed
    by a closing bracket.

    Args:
        keys: Uniform values in ``[0, 1)`` of shape
            ``(batch_size, 2 * max_pairs + 1)``, which give the random
            arrangements.
        pairs: The number of pairs of each string, of shape
            ``(batch_size,)``, at most ``max_pairs``.

    Returns:
        A tensor of shape ``(batch_size, 2 * max_pairs)`` with 1 for an
            opening bracket, -1 for a closing one and 0 after the
            string.
    """
    pairs = pairs.unsqueeze(1)
    steps = torch.arange(keys.shape[1], device=keys.device)
    used = steps < 2 * pairs + 1
    # the unused positions are sorted after the used ones
    order = keys.masked_fill(~used, 2.0).argsort(dim=1)
    arrangement = torch.where(order < pairs, 1, -1)
    height = arrangement.cumsum(dim=1).masked_fill(~used, keys.shape[1])
    lowest = height == height.min(dim=1, keepdim=True).values
    # the rotation starts after the first lowest point
    first = (lowest.long().cumsum(dim=1) == 0).sum(dim=1, keepdim=True)
    source = (first + 1 + steps[:-1]) % (2 * pairs + 1)
    return torch.where(steps[:-1] < 2 * pairs, arrangement.gather(1, source), 0)


def _make_dyck_tokens(
    brackets: torch.Tensor, types: torch.Tensor, num_types: int, seq_len: int
) -> dict[str, torch.Tensor]:
    r"""Make the tokens of balanced strings and the expected closing
    brackets.

    Args:
        brackets: The strings, of shape ``(batch_size, length)``, as
            made by ``_make_brackets``.
        types: The type of the bracket opened at each step, of shape
            ``(batch_size, length)``, in ``[0, num_types)``. The values
            of the other steps are ignored.
        num_types: The number of types of brackets.
        seq_len: The number of time steps, at least ``length``.

    Returns:
        The ``input`` and ``target`` tensors, of shape
            ``(batch_size, seq_len)``.
    """
    batch_size, length = brackets.shape
    inputs = brackets.new_zeros(batch_size, seq_len)
    target = brackets.new_zeros(batch_size, seq_len)
    # the opening token at each depth; the depth 0 holds the blank
    stack = brackets.new_zeros(batch_size, length + 1)
    depth = brackets.new_zeros(batch_size, 1)
    for t in range(length):
        step = brackets[:, t : t + 1]
        opening = step > 0
        token = types[:, t : t + 1] + 1
        closed = stack.gather(1, depth) + num_types
        inputs[:, t : t + 1] = torch.where(opening, token, torch.where(step < 0, closed, 0))
        depth = depth + step
        stack.scatter_(1, depth, torch.where(opening, token, stack.gather(1, depth)))
        top = stack.gather(1, depth)
        target[:, t : t + 1] = torch.where((depth > 0) & (step != 0), top + num_types, 0)
    return {ct.INPUT: inputs, ct.TARGET: target}
