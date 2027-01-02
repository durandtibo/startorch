r"""Contain the balanced strings of brackets (Dyck languages)."""

from __future__ import annotations

__all__ = ["parentheses", "parentheses_tokens"]

import torch
from coola.validation import validate_ge, validate_int

from startorch import constants as ct
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.op import op
from startorch.core.var import Var
from startorch.datasets.sequence.utils import check_length, draw_lengths
from startorch.laws import Integer, Uniform
from startorch.ops import Cast, Select
from startorch.utils.mask import make_mask


def _infer_parentheses_tokens(*_variables: Var, num_types: int, **_: object) -> Var:
    r"""Describe the output of ``parentheses_tokens``.

    Returns:
        The description of the tokens of a step.
    """
    return Var("int", (3,), categories=2 * num_types + 1)


@op(infer=_infer_parentheses_tokens, axis="time")
def parentheses_tokens(
    keys: torch.Tensor,
    types: torch.Tensor,
    fraction: torch.Tensor,
    *,
    num_types: int,
    min_pairs: int | None,
) -> torch.Tensor:
    r"""Make the input, the target and the
    padding mask of balanced strings of brackets.

    The inputs are values uniform in ``[0, 1)`` of shape
    ``(num_examples, length, 2)``, which give the arrangements of the
    brackets, the types of the brackets of shape
    ``(num_examples, length)`` and values uniform in ``[0, 1)`` of shape
    ``(num_examples, length)``, whose first column gives the number of
    pairs of each string. The output has the shape
    ``(num_examples, length, 3)``: input, target and mask.

    Args:
        keys: The values described above.
        types: The values described above.
        fraction: The values described above.
        num_types: The number of types of brackets.
        min_pairs: ``None`` or the minimum number of pairs.

    Returns:
        The tokens.

    Example usage:

    ```pycon

    >>> from functools import partial
    >>> import torch
    >>> from startorch.datasets.sequence.parentheses import parentheses_tokens
    >>> op = partial(parentheses_tokens.apply, num_types=1, min_pairs=None)
    >>> keys = torch.rand(1, 2, 2)
    >>> types = torch.zeros(1, 2, dtype=torch.long)
    >>> op(keys, types, torch.zeros(1, 2))[..., 0]
    tensor([[1, 2]])

    ```
    """
    length = types.shape[1]
    check_length(length, 2 * (min_pairs or 1))
    max_pairs = length // 2
    min_pairs = max_pairs if min_pairs is None else min_pairs
    pairs = draw_lengths(fraction[:, 0], min_pairs, max_pairs)
    brackets = _make_brackets(keys.flatten(1)[:, : 2 * max_pairs + 1], pairs)
    tokens, target = _make_dyck_tokens(brackets, types, num_types, length)
    mask = make_mask(2 * pairs, length).long()
    return torch.stack([tokens, target, mask], dim=-1)


@recipe(difficulty=("num_types",), budget_ms=25.0, defaults={"time": 100})
def parentheses(*, num_types: int = 2, min_pairs: int | None = None) -> Model:
    r"""Implement balanced strings of brackets (Dyck languages).

    ``input`` is a balanced string. ``target`` is, at each step, the
    closing bracket expected after reading the input up to this step:
    the one of the last bracket that is still open, or 0 if all the
    brackets are closed.

    The token 0 is the blank, the opening brackets are
    ``1 .. num_types`` and the closing bracket of the opening bracket
    ``i`` is ``i + num_types``. A string of ``n`` pairs is uniform over
    the balanced arrangements of ``n`` pairs, and the type of each pair
    is uniform. A batch needs ``length >= 2``, and ``n`` is at most
    ``length // 2``. The steps after the string are blanks.

    Difficulty: the length of the sequences, and ``num_types``.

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
            or at sampling if ``length`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import parentheses
    >>> parentheses(num_types=2).sample(2, sizes={"time": 6}, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """
    validate_int(num_types, name="num_types")
    validate_ge(num_types, 1, name="num_types")
    if min_pairs is not None:
        validate_int(min_pairs, name="min_pairs")
        validate_ge(min_pairs, 1, name="min_pairs")
        min_pairs = int(min_pairs)
    num_types = int(num_types)
    variables = {
        "keys": Uniform(shape=(2,), axes="time"),
        "types": Integer(0, num_types, axes="time"),
        "fraction": Uniform(axes="time"),
        "tokens": parentheses_tokens(
            "keys", "types", "fraction", num_types=num_types, min_pairs=min_pairs
        ),
        ct.INPUT: Select(0)("tokens"),
        ct.TARGET: Select(1)("tokens"),
    }
    outputs = [ct.INPUT, ct.TARGET]
    if min_pairs is not None:
        variables[ct.TIME_MASK] = Cast("bool")(Select(2)("tokens"))
        outputs.append(ct.TIME_MASK)
    roles = {"input": "input", "target": "target"}
    if ct.TIME_MASK in outputs:
        roles[ct.TIME_MASK] = "input"
    return Model(variables, outputs=outputs, roles=roles)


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
) -> tuple[torch.Tensor, torch.Tensor]:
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
        The input and target tensors, of shape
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
    return inputs, target
