r"""Contain the multi-hop recall task."""

from __future__ import annotations

__all__ = ["_infer_hop_steps", "hop_tokens", "multi_hop_recall"]

import torch
from coola.validation import validate_ge, validate_int

from startorch import constants as ct
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.op import op
from startorch.core.var import Var
from startorch.datasets.sequence.utils import check_length
from startorch.laws import Integer, Uniform
from startorch.ops import Select
from startorch.processes import Arange


def _infer_hop_tokens(*_variables: Var, num_keys: int, **_: object) -> Var:
    r"""Describe the output of ``hop_tokens``.

    Returns:
        The description of the tokens of a step.
    """
    return Var("int", (2,), categories=num_keys + 1)


@op(infer=_infer_hop_tokens, axis="time")
def hop_tokens(
    steps: torch.Tensor,
    keys: torch.Tensor,
    order: torch.Tensor,
    start: torch.Tensor,
    *,
    num_pairs: int,
    num_hops: int,
    **_: object,
) -> torch.Tensor:
    r"""Make the input and the target of the
    multi-hop recall task.

    The inputs are the time steps, of shape ``(num_examples, length)``,
    then, repeated over time, values uniform in ``[0, 1)`` of shape
    ``(num_keys,)``, which give the distinct keys of the chain, values
    uniform in ``[0, 1)`` of shape ``(num_pairs,)``, which give the order
    of the pairs, and the position of the queried key in the chain. The
    output has the shape ``(num_examples, length, 2)``: input and target.

    Args:
        steps: The values described above.
        keys: The values described above.
        order: The values described above.
        start: The values described above.
        num_pairs: The number of pairs.
        num_hops: The number of links to follow.

    Returns:
        The tokens.

    Example usage:

    ```pycon

    >>> from functools import partial
    >>> import torch
    >>> from startorch.datasets.sequence.multi_hop import hop_tokens
    >>> op = partial(hop_tokens.apply, num_pairs=2, num_keys=3, num_hops=2)
    >>> keys = torch.tensor([[[0.1, 0.2, 0.3]]]).expand(1, 5, 3)
    >>> order = torch.tensor([[[0.9, 0.1]]]).expand(1, 5, 2)
    >>> op(torch.arange(5).view(1, 5), keys, order, torch.zeros(1, 5, dtype=torch.long))
    tensor([[[2, 0],
             [3, 0],
             [1, 0],
             [2, 0],
             [1, 3]]])

    ```
    """
    check_length(steps.shape[1], 2 * num_pairs + 1)
    chain = keys[:, 0].argsort(dim=1)[:, : num_pairs + 1] + 1
    pairs = order[:, 0].argsort(dim=1)
    start = start[:, :1]
    tokens = steps.new_zeros(steps.shape)
    tokens[:, : 2 * num_pairs : 2] = chain.gather(1, pairs)
    tokens[:, 1 : 2 * num_pairs : 2] = chain.gather(1, pairs + 1)
    tokens[:, 2 * num_pairs : 2 * num_pairs + 1] = chain.gather(1, start)
    target = steps.new_zeros(steps.shape)
    target[:, 2 * num_pairs : 2 * num_pairs + 1] = chain.gather(1, start + num_hops)
    return torch.stack([tokens, target], dim=-1)


def _infer_hop_steps(*_variables: Var, num_keys: int, num_hops: int, **_: object) -> Var:
    r"""Describe the output of ``hop_steps``.

    Returns:
        The description of the keys.
    """
    return Var("int", (num_hops,), categories=num_keys + 1)


@op(infer=_infer_hop_steps)
def hop_steps(
    keys: torch.Tensor, start: torch.Tensor, *, num_hops: int, **_: object
) -> torch.Tensor:
    r"""List the keys that the hops of the multi-hop recall task reach,
    see ``hop_tokens``.

    Args:
        keys: The uniform values that give the keys of the chain, of
            shape ``(num_examples, num_keys)``.
        start: The position of the queried key in the chain.
        num_hops: The number of links to follow.

    Returns:
        The keys, of shape ``(num_examples, num_hops)``: the last one is
            the answer.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.multi_hop import hop_steps
    >>> hop_steps.apply(torch.tensor([[0.3, 0.1, 0.2]]), torch.tensor([0]), num_hops=2)
    tensor([[3, 1]])

    ```
    """
    chain = keys.argsort(dim=1) + 1
    positions = start.unsqueeze(1) + torch.arange(1, num_hops + 1, device=start.device)
    return chain.gather(1, positions)


@recipe(difficulty=("num_hops", "num_pairs"), budget_ms=5.0, defaults={"time": 100})
def multi_hop_recall(
    *, num_pairs: int = 4, num_hops: int = 2, num_keys: int = 16, scratchpad: bool = False
) -> Model:
    r"""Implement the multi-hop recall task: a model reads links between
    keys, then a key, and has to give the key that is ``num_hops`` links
    further.

    The links form one chain of ``num_pairs + 1`` distinct keys, and they
    are given in a random order. ``input`` is ``num_pairs`` pairs
    ``(key, next key)``, then the query key, then blanks. ``target`` is
    blanks, except at the step of the query, where it is the answer.

    The token 0 is the blank and the keys are ``1 .. num_keys``. A batch
    needs ``length >= 2 * num_pairs + 1``.

    Difficulty: ``num_hops`` and ``num_pairs``.

    Args:
        num_pairs: The number of links, at least 1.
        num_hops: The number of links to follow, in
            ``[1, num_pairs]``.
        num_keys: The number of keys, greater than ``num_pairs``.
        scratchpad: If ``True``, the batch has the key ``'scratchpad'``,
            the keys that the successive hops reach, of shape
            ``(num_examples, num_hops)``.

    Raises:
        TypeError: if an argument is not an integer.
        ValueError: if an argument is not in its range, or at sampling if
            ``length`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import multi_hop_recall
    >>> multi_hop_recall(num_pairs=3).sample(2, sizes={"time": 7}, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """
    validate_int(num_pairs, name="num_pairs")
    validate_ge(num_pairs, 1, name="num_pairs")
    validate_int(num_hops, name="num_hops")
    validate_ge(num_hops, 1, name="num_hops")
    validate_ge(num_pairs, num_hops, name="num_pairs")
    validate_int(num_keys, name="num_keys")
    validate_ge(num_keys, num_pairs + 1, name="num_keys")
    num_pairs = int(num_pairs)
    num_hops = int(num_hops)
    num_keys = int(num_keys)
    variables = {
        "steps": Arange(),
        "keys": Uniform(shape=(num_keys,)),
        "order": Uniform(shape=(num_pairs,)),
        "start": Integer(0, num_pairs - num_hops + 1),
        "tokens": hop_tokens(
            "steps",
            "keys",
            "order",
            "start",
            num_pairs=num_pairs,
            num_keys=num_keys,
            num_hops=num_hops,
        ),
        ct.INPUT: Select(0)("tokens"),
        ct.TARGET: Select(1)("tokens"),
    }
    outputs = [ct.INPUT, ct.TARGET]
    roles = {"input": "input", "target": "target"}
    if scratchpad:
        variables["scratchpad"] = hop_steps("keys", "start", num_keys=num_keys, num_hops=num_hops)
        outputs.append("scratchpad")
        roles["scratchpad"] = "target"
    return Model(variables, outputs=outputs, roles=roles)
