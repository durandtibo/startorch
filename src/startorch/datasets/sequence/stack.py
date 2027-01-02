r"""Contain the task of the operations of a stack."""

from __future__ import annotations

__all__ = ["_infer_stack_depths", "stack_operations", "stack_tokens"]

import torch
from coola.validation import (
    validate_ge,
    validate_int,
    validate_number,
    validate_range,
)

from startorch import constants as ct
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.op import op
from startorch.core.var import Var
from startorch.laws import Integer, Uniform
from startorch.ops import Select


def _infer_stack_tokens(*_variables: Var, num_symbols: int, **_: object) -> Var:
    r"""Describe the output of ``stack_tokens``.

    Returns:
        The description of the tokens of a step.
    """
    return Var("int", (2,), categories=num_symbols + 2)


@op(infer=_infer_stack_tokens, axis="time")
def stack_tokens(
    symbols: torch.Tensor, uniform: torch.Tensor, *, num_symbols: int, push_prob: float
) -> torch.Tensor:
    r"""Implement the operation that applies pushes and pops to an empty
    stack.

    The inputs are symbols in ``[0, num_symbols)`` and values uniform in
    ``[0, 1)``, both of shape ``(num_examples, length)``: a step is a push
    of its symbol if its value is lower than ``push_prob``, and a pop
    otherwise. The output has the shape ``(num_examples, length, 2)``:
    input and target.

    Args:
        symbols: The values described above.
        uniform: The values described above.
        num_symbols: The number of symbols.
        push_prob: The probability of a push.

    Returns:
        The tokens.

    Example usage:

    ```pycon

    >>> from functools import partial
    >>> import torch
    >>> from startorch.datasets.sequence.stack import stack_tokens
    >>> op = partial(stack_tokens.apply, num_symbols=2, push_prob=0.5)
    >>> op(torch.tensor([[0, 1, 0, 0]]), torch.tensor([[0.0, 0.0, 0.9, 0.9]]))
    tensor([[[1, 1],
             [2, 2],
             [3, 1],
             [3, 0]]])

    ```
    """
    batch_size, length = symbols.shape
    push = uniform < push_prob
    tokens = torch.where(push, symbols + 1, num_symbols + 1)
    target = symbols.new_zeros(symbols.shape)
    # the position 0 is the blank of the empty stack
    stack = symbols.new_zeros(batch_size, length + 1)
    depth = symbols.new_zeros(batch_size, 1)
    for t in range(length):
        pushed = push[:, t : t + 1]
        top = depth + pushed.long()
        stack.scatter_(1, top, torch.where(pushed, symbols[:, t : t + 1] + 1, stack.gather(1, top)))
        depth = torch.where(pushed, top, (depth - 1).clamp(min=0))
        target[:, t : t + 1] = stack.gather(1, depth)
    return torch.stack([tokens, target], dim=-1)


def _infer_stack_depths(*_variables: Var, **_: object) -> Var:
    r"""Describe the output of ``stack_depths``.

    Returns:
        The description of the depth of a step.
    """
    return Var("int", ())


@op(infer=_infer_stack_depths, axis="time")
def stack_depths(uniform: torch.Tensor, *, push_prob: float) -> torch.Tensor:
    r"""Compute the number of symbols in the stack after each step, see
    ``stack_tokens``.

    Args:
        uniform: The values that choose the pushes, of shape
            ``(num_examples, length)``.
        push_prob: The probability of a push.

    Returns:
        The depths, of shape ``(num_examples, length)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.stack import stack_depths
    >>> stack_depths.apply(torch.tensor([[0.0, 0.9, 0.9, 0.0]]), push_prob=0.5)
    tensor([[1, 0, 0, 1]])

    ```
    """
    steps = torch.where(uniform < push_prob, 1, -1)
    depth = steps.new_zeros(len(steps))
    depths = steps.new_zeros(steps.shape)
    for t in range(steps.shape[1]):
        depth = (depth + steps[:, t]).clamp(min=0)
        depths[:, t] = depth
    return depths


@recipe(difficulty=("push_prob",), budget_ms=10.0, defaults={"time": 100})
def stack_operations(
    *, num_symbols: int = 8, push_prob: float = 0.6, scratchpad: bool = False
) -> Model:
    r"""Implement the tracking of a stack: a model reads pushes and pops
    and has to give the top of the stack after each of them.

    ``input`` is the symbol that is pushed, or the token of a pop.
    ``target`` is the symbol at the top of the stack after the step, or
    the blank if the stack is empty. The stack starts empty, and popping
    an empty stack leaves it empty.

    The token 0 is the blank, the symbols are ``1 .. num_symbols`` and
    ``num_symbols + 1`` is the pop.

    Difficulty: ``push_prob``, which gives the depth of the stack.

    Args:
        num_symbols: The number of symbols, at least 1.
        push_prob: The probability of a push, in ``[0, 1]``.
        scratchpad: If ``True``, the batch has the key ``'scratchpad'``,
            the number of symbols in the stack after each step.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import stack_operations
    >>> stack_operations().sample(2, sizes={"time": 6}, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """
    validate_int(num_symbols, name="num_symbols")
    validate_ge(num_symbols, 1, name="num_symbols")
    validate_number(push_prob, name="push_prob")
    validate_range(push_prob, 0.0, 1.0, name="push_prob")
    num_symbols = int(num_symbols)
    push_prob = float(push_prob)
    variables = {
        "symbols": Integer(0, num_symbols, axes="time"),
        "uniform": Uniform(axes="time"),
        "tokens": stack_tokens("symbols", "uniform", num_symbols=num_symbols, push_prob=push_prob),
        ct.INPUT: Select(0)("tokens"),
        ct.TARGET: Select(1)("tokens"),
    }
    outputs = [ct.INPUT, ct.TARGET]
    roles = {"input": "input", "target": "target"}
    if scratchpad:
        variables["scratchpad"] = stack_depths("uniform", push_prob=push_prob)
        outputs.append("scratchpad")
        roles["scratchpad"] = "target"
    return Model(variables, outputs=outputs, roles=roles)
