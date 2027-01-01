r"""Contain the task of the recognition of a regular language."""

from __future__ import annotations

__all__ = ["AutomatonTokens", "RegularGrammar"]

from collections.abc import Iterable
from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_isinstance
from typing_extensions import override

from startorch import constants as ct
from startorch.datasets.base import DatasetModel
from startorch.datasets.sequence.utils import TokenOp
from startorch.laws import Integer
from startorch.ops import Select
from startorch.utils.tensor import to_data_tensor
from startorch.utils.validation import validate_ndim

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.stream import Stream


class AutomatonTokens(TokenOp):
    r"""Implement the operation that reads symbols with a deterministic
    finite automaton.

    The input contains the symbols, of shape ``(num_examples, length)``,
    and the output has the shape ``(num_examples, length, 2)``: input and
    target.

    Args:
        transitions: The next state of each state and symbol, of shape
            ``(num_states, num_symbols)``.
        accepting: Whether each state is accepting.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.regular import AutomatonTokens
    >>> op = AutomatonTokens(torch.tensor([[0, 1], [1, 0]]), torch.tensor([True, False]))
    >>> op.apply(torch.tensor([[1, 0, 1]]))
    tensor([[[2, 1],
             [1, 1],
             [2, 2]]])

    ```
    """

    num_inputs: ClassVar[int | None] = 1

    def __init__(self, transitions: torch.Tensor, accepting: torch.Tensor) -> None:
        super().__init__(num_columns=2, num_tokens=max(transitions.shape[1], 2) + 1)
        self._transitions = transitions
        self._accepting = accepting

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        (symbols,) = inputs
        transitions = self._transitions.to(symbols.device)
        accepting = self._accepting.to(symbols.device)
        target = symbols.new_zeros(symbols.shape)
        state = symbols.new_zeros(symbols.shape[0])
        for t in range(symbols.shape[1]):
            state = transitions[state, symbols[:, t]]
            target[:, t] = accepting[state].long() + 1
        return torch.stack([symbols + 1, target], dim=-1)


class RegularGrammar(DatasetModel):
    r"""Implement the recognition of a regular language, given by a
    deterministic finite automaton.

    ``input`` is a string of uniform random symbols, and ``target`` is, at
    each step, 2 if the string read up to this step belongs to the
    language and 1 otherwise. The automaton starts in the state 0.

    The token 0 is the blank and the symbol ``s`` is the token ``s + 1``.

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

    >>> from startorch.datasets.sequence import RegularGrammar
    >>> # the strings with an even number of the symbol 1
    >>> parity = RegularGrammar([[0, 1], [1, 0]], accepting=[0])
    >>> parity.sample(2, length=5, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    def __init__(
        self,
        transitions: torch.Tensor | Sequence[Sequence[int]],
        *,
        accepting: Sequence[int],
    ) -> None:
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
        super().__init__(transitions=table.long(), accepting=states)

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        transitions = self._args["transitions"]
        accepting = torch.zeros(transitions.shape[0], dtype=torch.bool, device="cpu")
        accepting[self._args["accepting"]] = True
        variables = {
            "symbols": Integer(0, transitions.shape[1], time=True),
            "tokens": AutomatonTokens(transitions, accepting)("symbols"),
            ct.INPUT: Select(0)("tokens"),
            ct.TARGET: Select(1)("tokens"),
        }
        return variables, [ct.INPUT, ct.TARGET]
