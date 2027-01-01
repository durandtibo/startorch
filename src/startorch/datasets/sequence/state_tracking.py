r"""Contain the state tracking task."""

from __future__ import annotations

__all__ = ["StateTracking", "TrackingTokens"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_ge, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.datasets.base import DatasetModel
from startorch.datasets.sequence.utils import TokenOp, check_length
from startorch.laws import Integer
from startorch.ops import Select
from startorch.processes import Arange

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class TrackingTokens(TokenOp):
    r"""Implement the operation that makes the input and the target of
    the state tracking task.

    The inputs are the time steps, of shape
    ``(num_examples, length)``, then, repeated over time, the first
    position of each swap, of shape ``(num_swaps,)``, the distance in
    ``[1, num_objects)`` to its second position, of the same shape, and
    the queried position. The output has the shape
    ``(num_examples, length, 2)``: input and target.

    Args:
        num_objects: The number of objects.
        num_swaps: The number of swaps.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.state_tracking import TrackingTokens
    >>> TrackingTokens(num_objects=3, num_swaps=1).apply(
    ...     torch.arange(3).view(1, 3),
    ...     torch.zeros(1, 3, 1, dtype=torch.long),
    ...     torch.ones(1, 3, 1, dtype=torch.long),
    ...     torch.zeros(1, 3, dtype=torch.long),
    ... )[0].tolist()
    [[1, 0], [2, 0], [1, 2]]

    ```
    """

    num_inputs: ClassVar[int | None] = 4

    def __init__(self, *, num_objects: int, num_swaps: int) -> None:
        super().__init__(num_columns=2, num_tokens=1 + num_objects)
        self._num_objects = num_objects
        self._num_swaps = num_swaps

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        steps, first, distance, query = inputs
        length = steps.shape[1]
        num_swaps = self._num_swaps
        check_length(length, 2 * num_swaps + 1)
        first = first[:, 0]
        second = (first + distance[:, 0]) % self._num_objects
        # the object at each position, which starts as its own position
        state = torch.arange(1, self._num_objects + 1, device=steps.device)
        state = state.repeat(len(steps), 1)
        for i in range(num_swaps):
            pair = torch.stack([first[:, i], second[:, i]], dim=1)
            state = state.scatter(1, pair, state.gather(1, pair.flip(1)))
        query = query[:, :1]
        tokens = first.new_zeros(steps.shape)
        tokens[:, : 2 * num_swaps : 2] = first + 1
        tokens[:, 1 : 2 * num_swaps : 2] = second + 1
        tokens[:, 2 * num_swaps : 2 * num_swaps + 1] = query + 1
        target = first.new_zeros(steps.shape)
        target[:, 2 * num_swaps : 2 * num_swaps + 1] = state.gather(1, query)
        return torch.stack([tokens, target], dim=-1)


class StateTracking(DatasetModel):
    r"""Implement the state tracking task: objects are swapped, then a
    model has to give the object at a position.

    The object ``i`` starts at the position ``i``. ``input`` is
    ``num_swaps`` pairs of positions whose objects are swapped, then the
    queried position, then blanks. ``target`` is blanks, except at the
    step of the query, where it is the object at this position.

    The token 0 is the blank, and the positions and objects are
    ``1 .. num_objects``. A batch needs ``length >= 2 * num_swaps + 1``.

    Args:
        num_objects: The number of objects, at least 2.
        num_swaps: The number of swaps, at least 1.

    Raises:
        TypeError: if a parameter is not an integer.
        ValueError: if a parameter is not in its range, or at sampling if
            ``length`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import StateTracking
    >>> StateTracking().sample(2, sizes={"time": 9}, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    def __init__(self, *, num_objects: int = 5, num_swaps: int = 4) -> None:
        validate_int(num_objects, name="num_objects")
        validate_ge(num_objects, 2, name="num_objects")
        validate_int(num_swaps, name="num_swaps")
        validate_ge(num_swaps, 1, name="num_swaps")
        super().__init__(num_objects=int(num_objects), num_swaps=int(num_swaps))

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_objects, num_swaps = self._args["num_objects"], self._args["num_swaps"]
        op = TrackingTokens(num_objects=num_objects, num_swaps=num_swaps)
        variables = {
            "steps": Arange(),
            "first": Integer(0, num_objects, shape=(num_swaps,)),
            "distance": Integer(1, num_objects, shape=(num_swaps,)),
            "query": Integer(0, num_objects),
            "tokens": op("steps", "first", "distance", "query"),
            ct.INPUT: Select(0)("tokens"),
            ct.TARGET: Select(1)("tokens"),
        }
        return variables, [ct.INPUT, ct.TARGET]
