r"""Contain the task of the recognition of palindromes."""

from __future__ import annotations

__all__ = ["palindrome_tokens", "palindromes"]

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
from startorch.datasets.sequence.utils import check_length, draw_lengths
from startorch.laws import Integer, Uniform
from startorch.ops import Select


def _infer_palindrome_tokens(*_variables: Var, num_symbols: int, **_: object) -> Var:
    r"""Describe the output of ``palindrome_tokens``.

    Returns:
        The description of the tokens of a step.
    """
    return Var("int", (2,), categories=num_symbols + 1)


@op(infer=_infer_palindrome_tokens, axis="time")
def palindrome_tokens(
    symbols: torch.Tensor, uniform: torch.Tensor, *, num_symbols: int, prob: float
) -> torch.Tensor:
    r"""Make the input and the target of the
    recognition of palindromes.

    The inputs are symbols in ``[0, num_symbols)``, of shape
    ``(num_examples, length)``, and values uniform in ``[0, 1)`` repeated
    over time, of shape ``(num_examples, length, 3)``: whether the string
    is a palindrome, the position of the symbol that is changed if it is
    not, and the change. The output has the shape
    ``(num_examples, length, 2)``: input and target.

    Args:
        symbols: The values described above.
        uniform: The values described above.
        num_symbols: The number of symbols.
        prob: The probability of a palindrome.

    Returns:
        The tokens.

    Example usage:

    ```pycon

    >>> from functools import partial
    >>> import torch
    >>> from startorch.datasets.sequence.palindrome import palindrome_tokens
    >>> op = partial(palindrome_tokens.apply, num_symbols=3, prob=1.0)
    >>> op(torch.tensor([[0, 2, 1, 1]]), torch.zeros(1, 4, 3))
    tensor([[[1, 0],
             [3, 0],
             [3, 0],
             [1, 2]]])

    ```
    """
    length = symbols.shape[1]
    check_length(length, 2)
    palindrome = uniform[:, 0, 0] < prob
    steps = torch.arange(length, device=symbols.device)
    tokens = symbols.gather(1, torch.minimum(steps, length - 1 - steps).expand_as(symbols))
    # change one symbol of the first half, which breaks the symmetry
    position = draw_lengths(uniform[:, 0, 1], 0, length // 2 - 1)
    shift = draw_lengths(uniform[:, 0, 2], 1, num_symbols - 1)
    changed = (steps == position.unsqueeze(1)) & ~palindrome.unsqueeze(1)
    tokens = torch.where(changed, (tokens + shift.unsqueeze(1)) % num_symbols, tokens)
    target = symbols.new_zeros(symbols.shape)
    target[:, -1] = palindrome.long() + 1
    return torch.stack([tokens + 1, target], dim=-1)


@recipe(difficulty=("num_symbols",), budget_ms=5.0, defaults={"time": 100})
def palindromes(*, num_symbols: int = 8, prob: float = 0.5) -> Model:
    r"""Implement the recognition of palindromes.

    ``input`` is a string of ``length`` symbols. ``target`` is blanks,
    except at the last step, where it is 2 if the string is a palindrome
    and 1 otherwise. A string that is not a palindrome differs from one by
    a single symbol.

    The token 0 is the blank and the symbols are ``1 .. num_symbols``. A
    batch needs ``length >= 2``.

    Difficulty: ``num_symbols``, and the length of the sequences.

    Args:
        num_symbols: The number of symbols, at least 2.
        prob: The probability of a palindrome, in ``[0, 1]``.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid, or at sampling if
            ``length`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import palindromes
    >>> palindromes().sample(2, sizes={"time": 6}, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """
    validate_int(num_symbols, name="num_symbols")
    validate_ge(num_symbols, 2, name="num_symbols")
    validate_number(prob, name="prob")
    validate_range(prob, 0.0, 1.0, name="prob")
    num_symbols = int(num_symbols)
    prob = float(prob)
    variables = {
        "symbols": Integer(0, num_symbols, axes="time"),
        "uniform": Uniform(shape=(3,)),
        "tokens": palindrome_tokens("symbols", "uniform", num_symbols=num_symbols, prob=prob),
        ct.INPUT: Select(0)("tokens"),
        ct.TARGET: Select(1)("tokens"),
    }
    return Model(
        variables, outputs=[ct.INPUT, ct.TARGET], roles={"input": "input", "target": "target"}
    )
