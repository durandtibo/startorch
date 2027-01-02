r"""Contain the task of the induction heads."""

from __future__ import annotations

__all__ = ["induction_heads", "induction_tokens"]

import torch
from coola.validation import validate_ge, validate_int

from startorch import constants as ct
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.op import op
from startorch.core.var import Var
from startorch.laws import Uniform
from startorch.ops import Select
from startorch.processes import Arange


def _infer_induction_tokens(*_variables: Var, num_symbols: int, **_: object) -> Var:
    r"""Describe the output of ``induction_tokens``.

    Returns:
        The description of the tokens of a step.
    """
    return Var("int", (2,), categories=num_symbols + 1)


@op(infer=_infer_induction_tokens, axis="time")
def induction_tokens(
    steps: torch.Tensor, keys: torch.Tensor, *, period: int, **_: object
) -> torch.Tensor:
    r"""Make the input and the target of a
    repeated block of distinct symbols.

    The inputs are the time steps, of shape ``(num_examples, length)``,
    and values uniform in ``[0, 1)`` repeated over time, of shape
    ``(num_examples, length, num_symbols)``, which give the symbols of the
    block. The output has the shape ``(num_examples, length, 2)``: input
    and target.

    Args:
        steps: The values described above.
        keys: The values described above.
        period: The length of the block, at most ``num_symbols``.

    Returns:
        The tokens.

    Example usage:

    ```pycon

    >>> from functools import partial
    >>> import torch
    >>> from startorch.datasets.sequence.induction import induction_tokens
    >>> op = partial(induction_tokens.apply, num_symbols=3, period=2)
    >>> keys = torch.tensor([[[0.2, 0.9, 0.1]]]).expand(1, 5, 3)
    >>> op(torch.arange(5).view(1, 5), keys)
    tensor([[[3, 0],
             [1, 0],
             [3, 1],
             [1, 3],
             [3, 1]]])

    ```
    """
    if not steps.shape[1]:
        # there is no key to read
        return steps.new_empty((*steps.shape, 2))
    # distinct symbols: the first ones of a random order
    block = keys[:, 0].argsort(dim=1)[:, :period] + 1
    tokens = block.gather(1, steps % period)
    following = block.gather(1, (steps + 1) % period)
    # a symbol has a known successor from its second occurrence
    target = following.masked_fill(steps < period, 0)
    return torch.stack([tokens, target], dim=-1)


@recipe(difficulty=("period",), budget_ms=5.0, defaults={"time": 100})
def induction_heads(*, num_symbols: int = 32, period: int = 8) -> Model:
    r"""Implement the task that induction heads solve: predict the symbol
    that followed the last occurrence of the current symbol.

    ``input`` is a block of ``period`` distinct random symbols, repeated.
    ``target`` is the next symbol, at the steps whose symbol has already
    been seen, and blanks during the first block. The token 0 is the blank
    and the symbols are ``1 .. num_symbols``.

    Difficulty: ``period``, the distance to the token to recall.

    Args:
        num_symbols: The number of symbols, at least ``period``.
        period: The length of the block, at least 1.

    Raises:
        TypeError: if an argument is not an integer.
        ValueError: if an argument is not in its range.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import induction_heads
    >>> induction_heads(period=4).sample(2, sizes={"time": 10}, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """
    validate_int(period, name="period")
    validate_ge(period, 1, name="period")
    validate_int(num_symbols, name="num_symbols")
    validate_ge(num_symbols, period, name="num_symbols")
    num_symbols = int(num_symbols)
    period = int(period)
    variables = {
        "steps": Arange(),
        "keys": Uniform(shape=(num_symbols,)),
        "tokens": induction_tokens("steps", "keys", num_symbols=num_symbols, period=period),
        ct.INPUT: Select(0)("tokens"),
        ct.TARGET: Select(1)("tokens"),
    }
    return Model(
        variables, outputs=[ct.INPUT, ct.TARGET], roles={"input": "input", "target": "target"}
    )
