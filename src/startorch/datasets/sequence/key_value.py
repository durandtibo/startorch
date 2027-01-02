r"""Contain the key-value recall task."""

from __future__ import annotations

__all__ = ["key_value_recall", "recall_tokens"]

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


def _infer_recall_tokens(
    *_variables: Var, num_keys: int, num_values: int, num_distractors: int, **_: object
) -> Var:
    r"""Describe the output of ``recall_tokens``.

    Returns:
        The description of the tokens of a step.
    """
    extra = num_values if num_distractors else 0
    return Var("int", (2,), categories=1 + num_keys + num_values + extra)


@op(infer=_infer_recall_tokens, axis="time")
def recall_tokens(
    *inputs: torch.Tensor, num_pairs: int, num_keys: int, num_values: int, num_distractors: int = 0
) -> torch.Tensor:
    r"""Make the input and the target of
    the key-value recall task.

    The inputs are the time steps, of shape
    ``(num_examples, length)``, then, repeated over time, values uniform
    in ``[0, 1)`` of shape ``(num_keys,)``, which give the distinct keys
    of a sequence, the values of shape ``(num_pairs,)`` and the index of
    the queried pair, and optionally the distractors of shape
    ``(num_distractors,)``, in ``[0, num_values)``. The output has the shape
    ``(num_examples, length, 2)``: input and target.

    Args:
        inputs: The values described above.
        num_pairs: The number of pairs.
        num_keys: The number of keys.
        num_values: The number of values.
        num_distractors: The number of distractors between the pairs and
            the query.

    Returns:
        The tokens.

    Example usage:

    ```pycon

    >>> from functools import partial
    >>> import torch
    >>> from startorch.datasets.sequence.key_value import recall_tokens
    >>> op = partial(recall_tokens.apply, num_pairs=1, num_keys=2, num_values=2)
    >>> op(
    ...     torch.arange(3).view(1, 3),
    ...     torch.tensor([[[0.1, 0.9]]]).expand(1, 3, 2),
    ...     torch.zeros(1, 3, 1, dtype=torch.long),
    ...     torch.zeros(1, 3, dtype=torch.long),
    ... )[..., 0]
    tensor([[1, 3, 1]])

    ```
    """
    steps, order, values, query, *distractors = inputs
    length = steps.shape[1]
    # the step of the query
    end = 2 * num_pairs + num_distractors
    check_length(length, end + 1)
    keys = order[:, 0].argsort(dim=1)[:, :num_pairs] + 1
    values = values[:, 0] + num_keys + 1
    query = query[:, :1]
    tokens = keys.new_zeros(steps.shape)
    tokens[:, : 2 * num_pairs : 2] = keys
    tokens[:, 1 : 2 * num_pairs : 2] = values
    if distractors:
        first = num_keys + num_values + 1
        tokens[:, 2 * num_pairs : end] = distractors[0][:, 0] + first
    tokens[:, end : end + 1] = keys.gather(1, query)
    target = keys.new_zeros(steps.shape)
    target[:, end : end + 1] = values.gather(1, query)
    return torch.stack([tokens, target], dim=-1)


@recipe(difficulty=("num_pairs", "num_distractors"), budget_ms=5.0, defaults={"time": 100})
def key_value_recall(
    *,
    num_pairs: int = 4,
    num_keys: int = 16,
    num_values: int = 16,
    num_distractors: int = 0,
) -> Model:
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

    Difficulty: ``num_pairs`` and ``num_distractors``.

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

    >>> from startorch.datasets.sequence import key_value_recall
    >>> key_value_recall(num_pairs=2).sample(2, sizes={"time": 6}, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """
    for name, value in (("num_pairs", num_pairs), ("num_values", num_values)):
        validate_int(value, name=name)
        validate_ge(value, 1, name=name)
    validate_int(num_keys, name="num_keys")
    validate_ge(num_keys, num_pairs, name="num_keys")
    validate_int(num_distractors, name="num_distractors")
    validate_ge(num_distractors, 0, name="num_distractors")
    num_pairs = int(num_pairs)
    num_keys = int(num_keys)
    num_values = int(num_values)
    num_distractors = int(num_distractors)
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
        "tokens": recall_tokens(
            *inputs,
            num_pairs=num_pairs,
            num_keys=num_keys,
            num_values=num_values,
            num_distractors=num_distractors,
        ),
        ct.INPUT: Select(0)("tokens"),
        ct.TARGET: Select(1)("tokens"),
    }
    return Model(
        variables, outputs=[ct.INPUT, ct.TARGET], roles={"input": "input", "target": "target"}
    )
