r"""Contain the state tracking task."""

from __future__ import annotations

__all__ = ["_infer_swap_states", "state_tracking", "tracking_tokens"]

import torch
from coola.validation import validate_ge, validate_int

from startorch import constants as ct
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.op import op
from startorch.core.var import Var
from startorch.datasets.sequence.utils import check_length
from startorch.laws import Integer
from startorch.ops import Select
from startorch.processes import Arange


def _infer_tracking_tokens(*_variables: Var, num_objects: int, **_: object) -> Var:
    r"""Describe the output of ``tracking_tokens``.

    Returns:
        The description of the tokens of a step.
    """
    return Var("int", (2,), categories=1 + num_objects)


@op(infer=_infer_tracking_tokens, axis="time")
def tracking_tokens(
    steps: torch.Tensor,
    first: torch.Tensor,
    distance: torch.Tensor,
    query: torch.Tensor,
    *,
    num_objects: int,
    num_swaps: int,
) -> torch.Tensor:
    r"""Make the input and the target of
    the state tracking task.

    The inputs are the time steps, of shape
    ``(num_examples, length)``, then, repeated over time, the first
    position of each swap, of shape ``(num_swaps,)``, the distance in
    ``[1, num_objects)`` to its second position, of the same shape, and
    the queried position. The output has the shape
    ``(num_examples, length, 2)``: input and target.

    Args:
        steps: The values described above.
        first: The values described above.
        distance: The values described above.
        query: The values described above.
        num_objects: The number of objects.
        num_swaps: The number of swaps.

    Returns:
        The tokens.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.state_tracking import tracking_tokens
    >>> tracking_tokens.apply(torch.arange(3).view(1, 3), torch.zeros(1, 3, 1, dtype=torch.long), torch.ones(1, 3, 1, dtype=torch.long), torch.zeros(1, 3, dtype=torch.long), num_objects=3, num_swaps=1)[0].tolist()
    [[1, 0], [2, 0], [1, 2]]

    ```
    """
    length = steps.shape[1]
    check_length(length, 2 * num_swaps + 1)
    first = first[:, 0]
    second = (first + distance[:, 0]) % num_objects
    # the object at each position, which starts as its own position
    state = torch.arange(1, num_objects + 1, device=steps.device)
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


def _infer_swap_states(*_variables: Var, num_objects: int, num_swaps: int, **_: object) -> Var:
    r"""Describe the output of ``swap_states``.

    Returns:
        The description of the states.
    """
    return Var("int", (num_swaps, num_objects), categories=1 + num_objects)


@op(infer=_infer_swap_states)
def swap_states(
    first: torch.Tensor, distance: torch.Tensor, *, num_objects: int, num_swaps: int
) -> torch.Tensor:
    r"""Compute the object at each position after each swap, see
    ``tracking_tokens``.

    Args:
        first: The first position of each swap, of shape
            ``(num_examples, num_swaps)``.
        distance: The distance to the second position, of the same
            shape.
        num_objects: The number of objects.
        num_swaps: The number of swaps.

    Returns:
        The states, of shape
            ``(num_examples, num_swaps, num_objects)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.state_tracking import swap_states
    >>> swap_states.apply(
    ...     torch.tensor([[0, 1]]), torch.tensor([[1, 1]]), num_objects=3, num_swaps=2
    ... )
    tensor([[[2, 1, 3],
             [2, 3, 1]]])

    ```
    """
    second = (first + distance) % num_objects
    state = torch.arange(1, num_objects + 1, device=first.device).repeat(len(first), 1)
    states = []
    for i in range(num_swaps):
        pair = torch.stack([first[:, i], second[:, i]], dim=1)
        state = state.scatter(1, pair, state.gather(1, pair.flip(1)))
        states.append(state)
    return torch.stack(states, dim=1)


@recipe(difficulty=("num_swaps", "num_objects"), budget_ms=5.0, defaults={"time": 100})
def state_tracking(*, num_objects: int = 5, num_swaps: int = 4, scratchpad: bool = False) -> Model:
    r"""Implement the state tracking task: objects are swapped, then a
    model has to give the object at a position.

    The object ``i`` starts at the position ``i``. ``input`` is
    ``num_swaps`` pairs of positions whose objects are swapped, then the
    queried position, then blanks. ``target`` is blanks, except at the
    step of the query, where it is the object at this position.

    The token 0 is the blank, and the positions and objects are
    ``1 .. num_objects``. A batch needs ``length >= 2 * num_swaps + 1``.

    Difficulty: ``num_swaps`` and ``num_objects``.

    Args:
        num_objects: The number of objects, at least 2.
        num_swaps: The number of swaps, at least 1.
        scratchpad: If ``True``, the batch has the key ``'scratchpad'``,
            the object at each position after each swap, of shape
            ``(num_examples, num_swaps, num_objects)``.

    Raises:
        TypeError: if a parameter is not an integer.
        ValueError: if a parameter is not in its range, or at sampling if
            ``length`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import state_tracking
    >>> state_tracking().sample(2, sizes={"time": 9}, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """
    validate_int(num_objects, name="num_objects")
    validate_ge(num_objects, 2, name="num_objects")
    validate_int(num_swaps, name="num_swaps")
    validate_ge(num_swaps, 1, name="num_swaps")
    num_objects = int(num_objects)
    num_swaps = int(num_swaps)
    variables = {
        "steps": Arange(),
        "first": Integer(0, num_objects, shape=(num_swaps,)),
        "distance": Integer(1, num_objects, shape=(num_swaps,)),
        "query": Integer(0, num_objects),
        "tokens": tracking_tokens(
            "steps", "first", "distance", "query", num_objects=num_objects, num_swaps=num_swaps
        ),
        ct.INPUT: Select(0)("tokens"),
        ct.TARGET: Select(1)("tokens"),
    }
    outputs = [ct.INPUT, ct.TARGET]
    roles = {"input": "input", "target": "target"}
    if scratchpad:
        variables["scratchpad"] = swap_states(
            "first", "distance", num_objects=num_objects, num_swaps=num_swaps
        )
        outputs.append("scratchpad")
        roles["scratchpad"] = "target"
    return Model(variables, outputs=outputs, roles=roles)
