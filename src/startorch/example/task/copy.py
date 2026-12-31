r"""Contain the example generator of the copy task."""

from __future__ import annotations

__all__ = ["Copy", "Reverse", "SortTask"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_ge, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.core.field import Field
from startorch.core.generator import Generator
from startorch.utils.mask import make_mask

if TYPE_CHECKING:
    from startorch.core.stream import Stream
    from startorch.utils.typing import Size

# the tokens that are not symbols
_BLANK = 0
_DELIMITER = 1
_NUM_SPECIAL = 2


class Copy(Generator):
    r"""Implement the example generator of the copy task: a model reads
    symbols, then a delimiter, and has to repeat the symbols.

    A sequence of ``n`` symbols uses ``2n + 1`` steps:

    - ``input`` is the symbols, the delimiter, then ``n`` blanks;
    - ``target`` is ``n + 1`` blanks, then the symbols.

    The token 0 is the blank, the token 1 is the delimiter and the
    symbols are uniform in ``[2, num_symbols + 2)``. ``size`` is
    ``(batch_size, seq_len)`` with ``seq_len >= 3``, and ``n`` is at
    most ``(seq_len - 1) // 2``. The steps after the sequence are
    blanks.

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
            1, or at generation if ``size`` does not have 2 dimensions
            or ``seq_len`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.example.task import Copy
    >>> batch = Copy(num_symbols=8).generate((2, 7))
    >>> batch
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    min_ndim = 2
    max_ndim = 2

    def __init__(self, *, num_symbols: int = 8, min_length: int | None = None) -> None:
        super().__init__()
        validate_int(num_symbols, name="num_symbols")
        validate_ge(num_symbols, 1, name="num_symbols")
        self._num_symbols = int(num_symbols)
        if min_length is not None:
            validate_int(min_length, name="min_length")
            validate_ge(min_length, 1, name="min_length")
            min_length = int(min_length)
        self._min_length = min_length
        field = Field("int", (), time=True)
        self.spec = {ct.INPUT: field, ct.TARGET: field}
        if self._min_length is not None:
            self.spec[ct.MASK] = Field("bool", (), time=True)

    def _generate(
        self, size: Size, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        batch_size, seq_len = size
        max_length = (seq_len - 1) // 2
        min_length = max_length if self._min_length is None else self._min_length
        if not 1 <= min_length <= max_length:
            required = 2 * (self._min_length or 1) + 1
            msg = f"`seq_len` has to be at least {required} (received {seq_len})"
            raise ValueError(msg)
        symbols = torch.randint(
            _NUM_SPECIAL,
            self._num_symbols + _NUM_SPECIAL,
            (batch_size, max_length),
            generator=stream.child("symbols").torch(device),
            device=device,
        )
        if self._min_length is None:
            lengths = torch.full((batch_size,), max_length, device=device)
        else:
            lengths = torch.randint(
                min_length,
                max_length + 1,
                (batch_size,),
                generator=stream.child("lengths").torch(device),
                device=device,
            )
        data = _make_copy_task(symbols, lengths, seq_len, self._make_answer(symbols, lengths))
        if self._min_length is not None:
            data[ct.MASK] = make_mask(2 * lengths + 1, seq_len)
        return data

    def _make_answer(self, symbols: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        r"""Make the symbols that the model has to give.

        Args:
            symbols: The symbols of the input, of shape
                ``(batch_size, max_length)``.
            lengths: The number of symbols of each sequence, of shape
                ``(batch_size,)``.

        Returns:
            The answer, of the shape of ``symbols``. Only the first
                ``lengths`` values of a row are used.
        """
        steps = torch.arange(symbols.shape[1], device=symbols.device)
        return symbols.masked_fill(steps >= lengths.unsqueeze(1), _BLANK)


def _make_copy_task(
    symbols: torch.Tensor, lengths: torch.Tensor, seq_len: int, answer: torch.Tensor | None = None
) -> dict[str, torch.Tensor]:
    r"""Make the input and the target of the copy task.

    Args:
        symbols: The symbols, of shape ``(batch_size, max_length)``.
            Only the first ``lengths`` symbols of a row are used.
        lengths: The number of symbols of each sequence, of shape
            ``(batch_size,)``, in ``[1, max_length]``.
        seq_len: The number of time steps, at least
            ``2 * max_length + 1``.
        answer: The symbols of the target, of the shape of
            ``symbols``. ``None`` means ``symbols``.

    Returns:
        The ``input`` and ``target`` tensors, of shape
            ``(batch_size, seq_len)``.
    """
    batch_size, max_length = symbols.shape
    steps = torch.arange(seq_len, device=symbols.device).expand(batch_size, seq_len)
    lengths = lengths.unsqueeze(1)
    padded = torch.nn.functional.pad(symbols, (0, seq_len - max_length), value=_BLANK)
    inputs = torch.where(steps < lengths, padded, _BLANK)
    inputs = torch.where(steps == lengths, _DELIMITER, inputs)
    # the step of the symbol to repeat at each step
    source = steps - lengths - 1
    repeated = (source >= 0) & (source < lengths)
    if answer is not None:
        padded = torch.nn.functional.pad(answer, (0, seq_len - max_length), value=_BLANK)
    target = torch.where(repeated, padded.gather(1, source.clamp(min=0)), _BLANK)
    return {ct.INPUT: inputs, ct.TARGET: target}


class Reverse(Copy):
    r"""Implement the example generator of the reverse task: a model
    reads symbols, then a delimiter, and has to give the symbols from
    the last one to the first one.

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
            1, or at generation if ``size`` does not have 2 dimensions
            or ``seq_len`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.example.task import Reverse
    >>> Reverse(num_symbols=8).generate((2, 7))
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    @override
    def _make_answer(self, symbols: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        steps = torch.arange(symbols.shape[1], device=symbols.device)
        return symbols.gather(1, (lengths.unsqueeze(1) - 1 - steps).clamp(min=0))


class SortTask(Copy):
    r"""Implement the example generator of the sorting task: a model
    reads symbols, then a delimiter, and has to give the symbols in
    increasing order.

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
            1, or at generation if ``size`` does not have 2 dimensions
            or ``seq_len`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.example.task import SortTask
    >>> SortTask(num_symbols=8).generate((2, 7))
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    @override
    def _make_answer(self, symbols: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        steps = torch.arange(symbols.shape[1], device=symbols.device)
        # the unused symbols are sorted after all the others
        last = self._num_symbols + _NUM_SPECIAL
        return symbols.masked_fill(steps >= lengths.unsqueeze(1), last).sort(dim=1).values
