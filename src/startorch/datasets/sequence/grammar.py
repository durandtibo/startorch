r"""Contain the strings of a context-free grammar."""

from __future__ import annotations

__all__ = ["ContextFreeGrammar", "GrammarTokens"]

from collections.abc import Iterable
from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_finite, validate_gt, validate_isinstance
from typing_extensions import override

from startorch import constants as ct
from startorch.datasets.base import DatasetModel
from startorch.datasets.sequence.utils import TokenOp
from startorch.laws import Uniform
from startorch.ops import Cast, Select

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


# an arithmetic expression over one variable
_EXPRESSIONS = (
    ("E", ("T", "+", "E"), 0.3),
    ("E", ("T",), 0.7),
    ("T", ("(", "E", ")"), 0.2),
    ("T", ("x",), 0.8),
)
# the number of rules that can be applied for each step of a string
_EXPANSIONS = 4


class GrammarTokens(TokenOp):
    r"""Implement the operation that derives strings of a context-free
    grammar, from the leftmost symbol.

    The input contains values uniform in ``[0, 1)`` of shape
    ``(num_examples, length, 4)``, which choose the rules. The output has
    the shape ``(num_examples, length, 3)``: token, next token and mask of
    the tokens.

    The symbols are integers: the nonterminals come first, then the
    terminals, whose token is their position among the terminals plus 1.

    Args:
        rules: The right side of each rule, of shape
            ``(num_rules, width)``, padded with -1.
        probabilities: The probability of each rule among the rules of its
            nonterminal, of shape ``(num_nonterminals, num_rules)``.
        num_terminals: The number of terminals.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.grammar import GrammarTokens
    >>> # S -> a
    >>> op = GrammarTokens(torch.tensor([[1]]), torch.ones(1, 1), num_terminals=1)
    >>> op.apply(torch.zeros(1, 2, 4))
    tensor([[[1, 0, 1],
             [0, 0, 0]]])

    ```
    """

    num_inputs: ClassVar[int | None] = 1

    def __init__(
        self, rules: torch.Tensor, probabilities: torch.Tensor, *, num_terminals: int
    ) -> None:
        super().__init__(num_columns=3, num_tokens=max(num_terminals + 1, 2))
        self._rules = rules
        self._probabilities = probabilities
        self._num_terminals = num_terminals

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (uniform,) = inputs
        batch_size, length = uniform.shape[:2]
        device = uniform.device
        rules = self._rules.to(device)
        cumulative = self._probabilities.to(device).cumsum(dim=1)
        cumulative = cumulative / cumulative[:, -1:]
        num_nonterminals, width = cumulative.shape[0], rules.shape[1]
        sizes = (rules >= 0).sum(dim=1)
        # the stack holds the symbols that remain to derive, the next one at the top
        depth = length + width
        stack = rules.new_zeros(batch_size, depth + width)
        height = rules.new_ones(batch_size)
        count = rules.new_zeros(batch_size)
        tokens = rules.new_zeros(batch_size, length + 1)
        rows = torch.arange(batch_size, device=device)
        for draw in uniform.reshape(batch_size, length * uniform.shape[2]).unbind(dim=1):
            active = (height > 0) & (count < length)
            if not active.any():
                break
            top = stack[rows, (height - 1).clamp(min=0)]
            height = height - active.long()
            emit = active & (top >= num_nonterminals)
            tokens[rows[emit], count[emit]] = top[emit] - num_nonterminals + 1
            count = count + emit.long()
            expand = active & (top < num_nonterminals)
            choice = torch.searchsorted(
                cumulative[top.clamp(max=num_nonterminals - 1)].contiguous(),
                draw.unsqueeze(1).to(cumulative.dtype).contiguous(),
                right=True,
            ).squeeze(1)
            # a string that needs a deeper stack is cut
            fits = height + sizes[choice] <= depth
            height = torch.where(expand & ~fits, 0, height)
            push = expand & fits
            size = sizes[choice]
            for i in range(width):
                inside = push & (i < size)
                # the first symbol of the rule is pushed last
                symbol = rules[choice, (size - 1 - i).clamp(min=0)]
                stack[rows[inside], (height + i)[inside]] = symbol[inside]
            height = height + torch.where(push, size, 0)
        string = tokens[:, :length]
        following = tokens[:, 1:]
        mask = torch.arange(length, device=device) < count.unsqueeze(1)
        return torch.stack([string, following, mask.long()], dim=-1)


class ContextFreeGrammar(DatasetModel):
    r"""Implement the strings of a probabilistic context-free grammar, to
    learn a language model of it.

    A string is derived from the left side of the first rule. ``input`` is
    the string, ``target`` is the next token of each step, and ``mask`` is
    ``True`` on the tokens of the string. The token 0 is the blank, and
    the terminals, the symbols that are on no left side, are
    ``1, 2, ...`` in the order of their first occurrence in the rules.

    A string is cut when it is longer than ``length``, when more than
    ``4 * length`` symbols are derived, or when more than about
    ``length`` symbols remain to derive.

    The default grammar gives arithmetic expressions:
    ``E -> T + E | T`` and ``T -> ( E ) | x``.

    For balanced brackets, see also ``Parentheses``, whose strings are
    uniform.

    Args:
        rules: The rules, each one ``(left, right, weight)``: a symbol, a
            non-empty list of symbols and a positive weight. The
            probability of a rule is its weight divided by the sum of the
            weights of its left side. ``None`` means the default grammar.

    Raises:
        TypeError: if ``rules`` is not iterable, a rule is not a list
            or a tuple, a symbol is not a string or a weight is not a
            number.
        ValueError: if a rule is not valid or there is no rule.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import ContextFreeGrammar
    >>> # a^n b^n
    >>> grammar = ContextFreeGrammar([("S", ["a", "S", "b"], 1.0), ("S", ["a", "b"], 1.0)])
    >>> sorted(grammar.sample(2, sizes={"time": 8}, rng=1))
    ['input', 'target', 'time_mask']

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {ct.TIME_MASK: "input"}

    def __init__(self, rules: Sequence[tuple[str, Sequence[str], float]] | None = None) -> None:
        rules = _EXPRESSIONS if rules is None else rules
        validate_isinstance(rules, Iterable, name="rules")
        checked = []
        for rule in rules:
            validate_isinstance(rule, (list, tuple), name="rule")
            if len(rule) != 3:
                msg = f"A rule has to be (left, right, weight) (received {rule})"
                raise ValueError(msg)
            left, right, weight = rule
            if not isinstance(left, str) or not all(isinstance(symbol, str) for symbol in right):
                msg = f"The symbols of a rule have to be strings (received {rule})"
                raise TypeError(msg)
            if isinstance(right, str) or not len(right):
                msg = f"The right side of a rule has to be a non-empty list (received {rule})"
                raise ValueError(msg)
            validate_finite(weight, name="weight")
            validate_gt(weight, 0, name="weight")
            checked.append([left, list(right), float(weight)])
        if not checked:
            msg = "`rules` has to have at least one rule"
            raise ValueError(msg)
        super().__init__(rules=checked)

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        rules = self._args["rules"]
        nonterminals = list(dict.fromkeys(left for left, _, _ in rules))
        terminals = list(
            dict.fromkeys(
                symbol for _, right, _ in rules for symbol in right if symbol not in nonterminals
            )
        )
        index = {symbol: i for i, symbol in enumerate(nonterminals + terminals)}
        width = max(len(right) for _, right, _ in rules)
        table = torch.full((len(rules), width), -1, dtype=torch.long, device="cpu")
        probabilities = torch.zeros(
            len(nonterminals), len(rules), dtype=torch.float64, device="cpu"
        )
        for i, (left, right, weight) in enumerate(rules):
            table[i, : len(right)] = torch.tensor([index[s] for s in right], device="cpu")
            probabilities[index[left], i] = weight
        op = GrammarTokens(table, probabilities.to(torch.float32), num_terminals=len(terminals))
        variables = {
            "uniform": Uniform(shape=(_EXPANSIONS,), axes="time"),
            "tokens": op("uniform"),
            ct.INPUT: Select(0)("tokens"),
            ct.TARGET: Select(1)("tokens"),
            ct.TIME_MASK: Cast("bool")(Select(2)("tokens")),
        }
        return variables, [ct.INPUT, ct.TARGET, ct.TIME_MASK]
