r"""Contain the task of the recognition of a regular language."""

from __future__ import annotations

__all__ = ["automaton_tokens", "regular_grammar"]

from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_isinstance

from startorch import constants as ct
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.op import op
from startorch.core.var import Var
from startorch.laws import Integer
from startorch.ops import Select
from startorch.utils.tensor import to_data_tensor
from startorch.utils.validation import validate_ndim

if TYPE_CHECKING:
    from collections.abc import Sequence


def _infer_automaton_tokens(*_variables: Var, transitions: torch.Tensor, **_: object) -> Var:
    r"""Describe the output of ``automaton_tokens``.

    Returns:
        The description of the tokens of a step.
    """
    return Var("int", (2,), categories=max(transitions.shape[1], 2) + 1)


@op(infer=_infer_automaton_tokens, axis="time")
def automaton_tokens(
    symbols: torch.Tensor, *, transitions: torch.Tensor, accepting: torch.Tensor
) -> torch.Tensor:
    r"""Implement the operation that reads symbols with a deterministic
    finite automaton.

    The input contains the symbols, of shape ``(num_examples, length)``,
    and the output has the shape ``(num_examples, length, 2)``: input and
    target.

    Args:
        symbols: The values described above.
        transitions: The next state of each state and symbol, of shape
            ``(num_states, num_symbols)``.
        accepting: Whether each state is accepting.

    Returns:
        The tokens.

    Example usage:

    ```pycon

    >>> from functools import partial
    >>> import torch
    >>> from startorch.datasets.sequence.regular import automaton_tokens
    >>> op = partial(automaton_tokens.apply, transitions=torch.tensor([[0, 1], [1, 0]]), accepting=torch.tensor([True, False]))
    >>> op(torch.tensor([[1, 0, 1]]))
    tensor([[[2, 1],
             [1, 1],
             [2, 2]]])

    ```
    """
    transitions = transitions.to(symbols.device)
    accepting = accepting.to(symbols.device)
    target = symbols.new_zeros(symbols.shape)
    state = symbols.new_zeros(symbols.shape[0])
    for t in range(symbols.shape[1]):
        state = transitions[state, symbols[:, t]]
        target[:, t] = accepting[state].long() + 1
    return torch.stack([symbols + 1, target], dim=-1)


@recipe(
    budget_ms=5.0,
    defaults={"time": 100},
    example={"transitions": [[0, 1], [1, 0]], "accepting": [0]},
)
def regular_grammar(
    transitions: torch.Tensor | Sequence[Sequence[int]],
    *,
    accepting: Sequence[int],
) -> Model:
    r"""Implement the recognition of a regular language, given by a
    deterministic finite automaton.

    ``input`` is a string of uniform random symbols, and ``target`` is, at
    each step, 2 if the string read up to this step belongs to the
    language and 1 otherwise. The automaton starts in the state 0.

    The token 0 is the blank and the symbol ``s`` is the token ``s + 1``.

    Difficulty: the length of the sequences.

    Args:
        transitions: The next state of each state and symbol: a tensor or
            nested lists of integers of shape
            ``(num_states, num_symbols)``, in ``[0, num_states)``.
        accepting: The indices of the accepting states. It can be empty.

    Raises:
        TypeError: if the values are not integers or ``accepting`` is
            not iterable.
        ValueError: if the shape or a state is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import regular_grammar
    >>> # the strings with an even number of the symbol 1
    >>> parity = regular_grammar([[0, 1], [1, 0]], accepting=[0])
    >>> parity.sample(2, sizes={"time": 5}, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """
    table = to_data_tensor(transitions).to(device="cpu", copy=True)
    validate_ndim(table, 2, "transitions")
    if table.is_floating_point() or table.dtype == torch.bool:
        msg = f"`transitions` has to contain integers (received {table.dtype})"
        raise TypeError(msg)
    num_states = table.shape[0]
    if not table.numel() or torch.any((table < 0) | (table >= num_states)):
        msg = f"`transitions` has to contain states in [0, {num_states})"
        raise ValueError(msg)
    validate_isinstance(accepting, Iterable, name="accepting")
    states = list(accepting)
    if not all(isinstance(state, int) and 0 <= state < num_states for state in states):
        msg = f"`accepting` has to contain states in [0, {num_states}) (received {states})"
        raise ValueError(msg)
    transitions = table.long()
    final = torch.zeros(transitions.shape[0], dtype=torch.bool, device="cpu")
    final[states] = True
    variables = {
        "symbols": Integer(0, transitions.shape[1], axes="time"),
        "tokens": automaton_tokens("symbols", transitions=transitions, accepting=final),
        ct.INPUT: Select(0)("tokens"),
        ct.TARGET: Select(1)("tokens"),
    }
    return Model(
        variables, outputs=[ct.INPUT, ct.TARGET], roles={"input": "input", "target": "target"}
    )
