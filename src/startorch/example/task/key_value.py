r"""Contain the example generator of the key-value recall task."""

from __future__ import annotations

__all__ = ["KeyValueRecall"]

from typing import TYPE_CHECKING

import torch
from coola.validation import validate_ge, validate_int

from startorch import constants as ct
from startorch.core.field import Field
from startorch.core.generator import Generator

if TYPE_CHECKING:
    from startorch.core.stream import Stream
    from startorch.utils.typing import Size


class KeyValueRecall(Generator):
    r"""Implement the example generator of the key-value recall task: a
    model reads pairs of a key and a value, then a key, and has to give
    its value.

    ``input`` is ``num_pairs`` pairs ``(key, value)``, then the query key,
    then blanks. ``target`` is blanks, except at the step of the query,
    where it is the value of the queried key. The keys of a sequence are
    distinct.

    The token 0 is the blank, the keys are ``1 .. num_keys`` and the
    values ``num_keys + 1 .. num_keys + num_values``. ``size`` is
    ``(batch_size, seq_len)`` with ``seq_len >= 2 * num_pairs + 1``.

    Args:
        num_pairs: The number of pairs of a sequence, at least 1.
        num_keys: The number of keys, at least ``num_pairs``.
        num_values: The number of values, at least 1.

    Raises:
        TypeError: if a parameter is not an integer.
        ValueError: if a parameter is not in its range, or at generation
            if ``size`` does not have 2 dimensions or ``seq_len`` is too
            short.

    Example usage:

    ```pycon

    >>> from startorch.example.task import KeyValueRecall
    >>> KeyValueRecall(num_pairs=2).generate((2, 6))
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    min_ndim = 2
    max_ndim = 2

    def __init__(self, *, num_pairs: int = 4, num_keys: int = 16, num_values: int = 16) -> None:
        super().__init__()
        for name, value in (("num_pairs", num_pairs), ("num_values", num_values)):
            validate_int(value, name=name)
            validate_ge(value, 1, name=name)
        validate_int(num_keys, name="num_keys")
        validate_ge(num_keys, num_pairs, name="num_keys")
        self._num_pairs = int(num_pairs)
        self._num_keys = int(num_keys)
        self._num_values = int(num_values)
        self.spec = {
            ct.INPUT: Field("int", (), time=True),
            ct.TARGET: Field("int", (), time=True),
        }

    def _generate(
        self, size: Size, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        if size[1] < 2 * self._num_pairs + 1:
            msg = (
                f"`size` has to be (batch_size, seq_len >= {2 * self._num_pairs + 1}) "
                f"(received {tuple(size)})"
            )
            raise ValueError(msg)
        batch_size = size[0]
        # the first positions of a random order are distinct keys
        order = torch.rand(
            batch_size, self._num_keys, generator=stream.child("keys").torch(device), device=device
        ).argsort(dim=1)
        keys = order[:, : self._num_pairs] + 1
        values = (
            torch.randint(
                self._num_values,
                (batch_size, self._num_pairs),
                generator=stream.child("values").torch(device),
                device=device,
            )
            + self._num_keys
            + 1
        )
        query = torch.randint(
            self._num_pairs,
            (batch_size, 1),
            generator=stream.child("query").torch(device),
            device=device,
        )
        inputs = keys.new_zeros(size)
        inputs[:, : 2 * self._num_pairs : 2] = keys
        inputs[:, 1 : 2 * self._num_pairs : 2] = values
        inputs[:, 2 * self._num_pairs : 2 * self._num_pairs + 1] = keys.gather(1, query)
        target = keys.new_zeros(size)
        target[:, 2 * self._num_pairs : 2 * self._num_pairs + 1] = values.gather(1, query)
        return {ct.INPUT: inputs, ct.TARGET: target}
