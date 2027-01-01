r"""Contain the multi-hop recall task."""

from __future__ import annotations

__all__ = ["HopTokens", "MultiHopRecall"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_ge, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.datasets.base import DatasetModel
from startorch.datasets.sequence.utils import TokenOp, check_length
from startorch.laws import Integer, Uniform
from startorch.ops import Select
from startorch.temporal import Arange

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.stream import Stream


class HopTokens(TokenOp):
    r"""Implement the operation that makes the input and the target of the
    multi-hop recall task.

    The inputs are the time steps, of shape ``(num_examples, length)``,
    then, repeated over time, values uniform in ``[0, 1)`` of shape
    ``(num_keys,)``, which give the distinct keys of the chain, values
    uniform in ``[0, 1)`` of shape ``(num_pairs,)``, which give the order
    of the pairs, and the position of the queried key in the chain. The
    output has the shape ``(num_examples, length, 2)``: input and target.

    Args:
        num_pairs: The number of pairs.
        num_keys: The number of keys.
        num_hops: The number of links to follow.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.multi_hop import HopTokens
    >>> op = HopTokens(num_pairs=2, num_keys=3, num_hops=2)
    >>> keys = torch.tensor([[[0.1, 0.2, 0.3]]]).expand(1, 5, 3)
    >>> order = torch.tensor([[[0.9, 0.1]]]).expand(1, 5, 2)
    >>> op.apply(torch.arange(5).view(1, 5), keys, order, torch.zeros(1, 5, dtype=torch.long))
    tensor([[[2, 0],
             [3, 0],
             [1, 0],
             [2, 0],
             [1, 3]]])

    ```
    """

    num_inputs: ClassVar[int | None] = 4

    def __init__(self, *, num_pairs: int, num_keys: int, num_hops: int) -> None:
        super().__init__(num_columns=2, num_tokens=num_keys + 1)
        self._num_pairs = num_pairs
        self._num_keys = num_keys
        self._num_hops = num_hops

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        steps, keys, order, start = inputs
        num_pairs = self._num_pairs
        check_length(steps.shape[1], 2 * num_pairs + 1)
        chain = keys[:, 0].argsort(dim=1)[:, : num_pairs + 1] + 1
        pairs = order[:, 0].argsort(dim=1)
        start = start[:, :1]
        tokens = steps.new_zeros(steps.shape)
        tokens[:, : 2 * num_pairs : 2] = chain.gather(1, pairs)
        tokens[:, 1 : 2 * num_pairs : 2] = chain.gather(1, pairs + 1)
        tokens[:, 2 * num_pairs : 2 * num_pairs + 1] = chain.gather(1, start)
        target = steps.new_zeros(steps.shape)
        target[:, 2 * num_pairs : 2 * num_pairs + 1] = chain.gather(1, start + self._num_hops)
        return torch.stack([tokens, target], dim=-1)


class MultiHopRecall(DatasetModel):
    r"""Implement the multi-hop recall task: a model reads links between
    keys, then a key, and has to give the key that is ``num_hops`` links
    further.

    The links form one chain of ``num_pairs + 1`` distinct keys, and they
    are given in a random order. ``input`` is ``num_pairs`` pairs
    ``(key, next key)``, then the query key, then blanks. ``target`` is
    blanks, except at the step of the query, where it is the answer.

    The token 0 is the blank and the keys are ``1 .. num_keys``. A batch
    needs ``length >= 2 * num_pairs + 1``.

    Args:
        num_pairs: The number of links, at least 1.
        num_hops: The number of links to follow, in
            ``[1, num_pairs]``.
        num_keys: The number of keys, greater than ``num_pairs``.

    Raises:
        TypeError: if an argument is not an integer.
        ValueError: if an argument is not in its range, or at sampling if
            ``length`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import MultiHopRecall
    >>> MultiHopRecall(num_pairs=3).sample(2, length=7, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    def __init__(self, *, num_pairs: int = 4, num_hops: int = 2, num_keys: int = 16) -> None:
        validate_int(num_pairs, name="num_pairs")
        validate_ge(num_pairs, 1, name="num_pairs")
        validate_int(num_hops, name="num_hops")
        validate_ge(num_hops, 1, name="num_hops")
        validate_ge(num_pairs, num_hops, name="num_pairs")
        validate_int(num_keys, name="num_keys")
        validate_ge(num_keys, num_pairs + 1, name="num_keys")
        super().__init__(num_pairs=int(num_pairs), num_hops=int(num_hops), num_keys=int(num_keys))

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_pairs, num_hops = self._args["num_pairs"], self._args["num_hops"]
        num_keys = self._args["num_keys"]
        op = HopTokens(num_pairs=num_pairs, num_keys=num_keys, num_hops=num_hops)
        variables = {
            "steps": Arange(),
            "keys": Uniform(shape=(num_keys,)),
            "order": Uniform(shape=(num_pairs,)),
            "start": Integer(0, num_pairs - num_hops + 1),
            "tokens": op("steps", "keys", "order", "start"),
            ct.INPUT: Select(0)("tokens"),
            ct.TARGET: Select(1)("tokens"),
        }
        return variables, [ct.INPUT, ct.TARGET]
