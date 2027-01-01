r"""Contain the key-value recall task."""

from __future__ import annotations

__all__ = ["KeyValueRecall", "RecallTokens"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_ge, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.datasets.base import DatasetModel
from startorch.datasets.sequence.utils import TokenOp, check_length
from startorch.laws import Integer, Uniform
from startorch.ops import Select
from startorch.processes import Arange

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class RecallTokens(TokenOp):
    r"""Implement the operation that makes the input and the target of
    the key-value recall task.

    The inputs are the time steps, of shape
    ``(num_examples, length)``, then, repeated over time, values uniform
    in ``[0, 1)`` of shape ``(num_keys,)``, which give the distinct keys
    of a sequence, the values of shape ``(num_pairs,)`` and the index of
    the queried pair, and optionally the distractors of shape
    ``(num_distractors,)``, in ``[0, num_values)``. The output has the shape
    ``(num_examples, length, 2)``: input and target.

    Args:
        num_pairs: The number of pairs.
        num_keys: The number of keys.
        num_values: The number of values.
        num_distractors: The number of distractors between the pairs and
            the query.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.key_value import RecallTokens
    >>> op = RecallTokens(num_pairs=1, num_keys=2, num_values=2)
    >>> op.apply(
    ...     torch.arange(3).view(1, 3),
    ...     torch.tensor([[[0.1, 0.9]]]).expand(1, 3, 2),
    ...     torch.zeros(1, 3, 1, dtype=torch.long),
    ...     torch.zeros(1, 3, dtype=torch.long),
    ... )[..., 0]
    tensor([[1, 3, 1]])

    ```
    """

    num_inputs: ClassVar[int | None] = None

    def __init__(
        self, *, num_pairs: int, num_keys: int, num_values: int, num_distractors: int = 0
    ) -> None:
        # the distractors have their own tokens, as many as the values
        extra = num_values if num_distractors else 0
        super().__init__(num_columns=2, num_tokens=1 + num_keys + num_values + extra)
        self._num_distractors = num_distractors
        self._num_pairs = num_pairs
        self._num_keys = num_keys
        self._num_values = num_values

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        steps, order, values, query, *distractors = inputs
        length = steps.shape[1]
        num_pairs = self._num_pairs
        # the step of the query
        end = 2 * num_pairs + self._num_distractors
        check_length(length, end + 1)
        keys = order[:, 0].argsort(dim=1)[:, :num_pairs] + 1
        values = values[:, 0] + self._num_keys + 1
        query = query[:, :1]
        tokens = keys.new_zeros(steps.shape)
        tokens[:, : 2 * num_pairs : 2] = keys
        tokens[:, 1 : 2 * num_pairs : 2] = values
        if distractors:
            first = self._num_keys + self._num_values + 1
            tokens[:, 2 * num_pairs : end] = distractors[0][:, 0] + first
        tokens[:, end : end + 1] = keys.gather(1, query)
        target = keys.new_zeros(steps.shape)
        target[:, end : end + 1] = values.gather(1, query)
        return torch.stack([tokens, target], dim=-1)


class KeyValueRecall(DatasetModel):
    r"""Implement the key-value recall task: a model reads pairs of a key
    and a value, then a key, and has to give its value.

    ``input`` is ``num_pairs`` pairs ``(key, value)``, then
    ``num_distractors`` distractors, then the query key, then
    blanks. ``target`` is blanks, except at the step of the query, where
    it is the value of the queried key. The keys of a sequence are
    distinct.

    The token 0 is the blank, the keys are ``1 .. num_keys`` and the
    values ``num_keys + 1 .. num_keys + num_values``. With distractors,
    they are the next ``num_values`` tokens. A batch needs
    ``length >= 2 * num_pairs + num_distractors + 1``.

    Args:
        num_pairs: The number of pairs of a sequence, at least 1.
        num_keys: The number of keys, at least ``num_pairs``.
        num_values: The number of values, at least 1.
        num_distractors: The number of tokens to ignore between the pairs
            and the query, at least 0.

    Raises:
        TypeError: if a parameter is not an integer.
        ValueError: if a parameter is not in its range, or at sampling if
            ``length`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import KeyValueRecall
    >>> KeyValueRecall(num_pairs=2).sample(2, sizes={"time": 6}, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    def __init__(
        self,
        *,
        num_pairs: int = 4,
        num_keys: int = 16,
        num_values: int = 16,
        num_distractors: int = 0,
    ) -> None:
        for name, value in (("num_pairs", num_pairs), ("num_values", num_values)):
            validate_int(value, name=name)
            validate_ge(value, 1, name=name)
        validate_int(num_keys, name="num_keys")
        validate_ge(num_keys, num_pairs, name="num_keys")
        validate_int(num_distractors, name="num_distractors")
        validate_ge(num_distractors, 0, name="num_distractors")
        super().__init__(
            num_pairs=int(num_pairs),
            num_keys=int(num_keys),
            num_values=int(num_values),
            num_distractors=int(num_distractors),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_pairs, num_keys = self._args["num_pairs"], self._args["num_keys"]
        num_values, num_distractors = self._args["num_values"], self._args["num_distractors"]
        op = RecallTokens(
            num_pairs=num_pairs,
            num_keys=num_keys,
            num_values=num_values,
            num_distractors=num_distractors,
        )
        inputs = ["steps", "order", "values", "query"]
        variables: dict[str, object] = {
            "steps": Arange(),
            "order": Uniform(shape=(num_keys,)),
            "values": Integer(0, num_values, shape=(num_pairs,)),
            "query": Integer(0, num_pairs),
        }
        if num_distractors:
            variables["distractors"] = Integer(0, num_values, shape=(num_distractors,))
            inputs.append("distractors")
        variables |= {
            "tokens": op(*inputs),
            ct.INPUT: Select(0)("tokens"),
            ct.TARGET: Select(1)("tokens"),
        }
        return variables, [ct.INPUT, ct.TARGET]
