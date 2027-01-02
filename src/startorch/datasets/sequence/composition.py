r"""Contain the task of the composition of functions, whose test split
has pairs of functions that the training split does not have."""

from __future__ import annotations

__all__ = ["_infer_composition_steps", "composition_tokens", "function_composition"]

import torch
from coola.validation import validate_ge, validate_in, validate_int, validate_range

from startorch import constants as ct
from startorch.core.expr import shared
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.op import op
from startorch.core.var import Var
from startorch.datasets.sequence.utils import check_length
from startorch.laws import Integer, Permutation
from startorch.ops import Select
from startorch.processes import Arange

# the tokens that are not symbols or functions
_BLANK = 0
_EQUALS = 1
_NUM_SPECIAL = 2

_SPLITS = ("train", "test")


def _infer_composition_tokens(
    *_variables: Var, num_symbols: int, num_functions: int, **_: object
) -> Var:
    r"""Describe the output of ``composition_tokens``.

    Returns:
        The description of the tokens of a step.
    """
    return Var("int", (2,), categories=_NUM_SPECIAL + num_symbols + num_functions)


@op(infer=_infer_composition_tokens, axis="time")
def composition_tokens(
    steps: torch.Tensor,
    symbol: torch.Tensor,
    pair: torch.Tensor,
    matrices: torch.Tensor,
    *,
    pairs: torch.Tensor,
    num_symbols: int,
    **_: object,
) -> torch.Tensor:
    r"""Make the input and the target of the
    composition of two functions.

    The inputs are the time steps, of shape
    ``(num_examples, length)``, then, repeated over time, the symbol and
    the index of the pair of functions, both of the same shape, and the
    permutation matrices of the functions, of shape
    ``(num_functions, num_symbols, num_symbols)``. The output has the shape ``(num_examples, length, 2)``: input and target.

    Args:
        steps: The values described above.
        symbol: The values described above.
        pair: The values described above.
        matrices: The values described above.
        pairs: The pairs ``(first, second)`` of functions that can be
            drawn, of shape ``(num_pairs, 2)``.
        num_symbols: The number of symbols.

    Returns:
        The tokens.

    Example usage:

    ```pycon

    >>> from functools import partial
    >>> import torch
    >>> from startorch.datasets.sequence.composition import composition_tokens
    >>> op = partial(composition_tokens.apply, pairs=torch.tensor([[0, 1]]), num_symbols=2, num_functions=2)
    >>> steps = torch.arange(4).view(1, 4)
    >>> functions = torch.tensor([[[0.0, 1.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]])
    >>> zeros = torch.zeros(1, 4).long()
    >>> op(steps, zeros, zeros, functions.expand(1, 4, 2, 2, 2))[0].tolist()
    [[2, 0], [4, 0], [5, 0], [1, 3]]

    ```
    """
    check_length(steps.shape[1], 4)
    # the value of each function on each symbol, of each example
    functions = matrices[:, 0].argmax(dim=-1)
    num_symbols = functions.shape[2]
    examples = torch.arange(len(steps), device=steps.device)
    symbol = symbol[:, 0]
    first, second = pairs.to(steps.device)[pair[:, 0]].unbind(dim=-1)
    tokens = steps.new_full(steps.shape, _BLANK)
    tokens[:, 0] = symbol + _NUM_SPECIAL
    tokens[:, 1] = first + _NUM_SPECIAL + num_symbols
    tokens[:, 2] = second + _NUM_SPECIAL + num_symbols
    tokens[:, 3] = _EQUALS
    target = steps.new_full(steps.shape, _BLANK)
    target[:, 3] = functions[examples, second, functions[examples, first, symbol]] + _NUM_SPECIAL
    return torch.stack([tokens, target], dim=-1)


def _make_pairs(num_functions: int, num_held_out: int, split: str) -> torch.Tensor:
    r"""Make the pairs of functions of the split.

    Args:
        num_functions: The number of functions.
        num_held_out: The number of held out functions for each one.
        split: ``'train'`` or ``'test'``.

    Returns:
        The pairs, of shape ``(num_pairs, 2)``.
    """
    indices = torch.arange(num_functions, device="cpu")
    pairs = torch.cartesian_prod(indices, indices)
    held_out = pairs.sum(dim=1) % num_functions < num_held_out
    return pairs[held_out if split == "test" else ~held_out]


def _infer_composition_steps(*_variables: Var, num_symbols: int, **_: object) -> Var:
    r"""Describe the output of ``composition_steps``.

    Returns:
        The description of the token.
    """
    return Var("int", (), categories=_NUM_SPECIAL + num_symbols)


@op(infer=_infer_composition_steps)
def composition_steps(
    symbol: torch.Tensor,
    pair: torch.Tensor,
    matrices: torch.Tensor,
    *,
    pairs: torch.Tensor,
    **_: object,
) -> torch.Tensor:
    r"""Compute the intermediate symbol ``f(x)`` of the composition of two
    functions, see ``composition_tokens``.

    Args:
        symbol: The symbol of each example.
        pair: The index of the pair of functions of each example.
        matrices: The permutation matrices of the functions.
        pairs: The pairs of functions that can be drawn.

    Returns:
        The token of ``f(x)``, of shape ``(num_examples,)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.composition import composition_steps
    >>> swap = torch.tensor([[[[0.0, 1.0], [1.0, 0.0]]]])
    >>> composition_steps.apply(
    ...     torch.tensor([0]), torch.tensor([0]), swap, pairs=torch.tensor([[0, 0]])
    ... )
    tensor([3])

    ```
    """
    functions = matrices.argmax(dim=-1)
    first = pairs.to(symbol.device)[pair, 0]
    examples = torch.arange(len(symbol), device=symbol.device)
    return functions[examples, first, symbol] + _NUM_SPECIAL


@recipe(difficulty=("num_symbols", "num_functions"), budget_ms=5.0, defaults={"time": 100})
def function_composition(
    *,
    num_symbols: int = 8,
    num_functions: int = 6,
    num_held_out: int = 1,
    split: str = "train",
    scratchpad: bool = False,
) -> Model:
    r"""Implement the composition of two functions, a task to study
    compositional generalization.

    The functions are random permutations of the symbols, shared by the
    examples of a task. ``input`` is a symbol ``x``, a function ``f``, a function
    ``g``, ``=``, then blanks. ``target`` is blanks, except at the step of
    ``=``, where it is ``g(f(x))``.

    The ordered pairs ``(f, g)`` are divided between two splits: a pair is
    held out if ``(f + g) % num_functions < num_held_out``. The split
    ``'train'`` draws the other pairs and the split ``'test'`` the held-out
    ones. Each function is in both splits at both positions, so the test
    split only has new combinations of known functions. The pairs of a
    split and the symbols are drawn uniformly.

    The token 0 is the blank, 1 is ``=``, the symbol ``s`` is the token
    ``s + 2`` and the function ``f`` is ``f + 2 + num_symbols``. A batch
    needs ``length >= 4``.

    Difficulty: ``num_symbols`` and ``num_functions``.

    Args:
        num_symbols: The number of symbols, at least 2.
        num_functions: The number of functions, at least 2.
        num_held_out: The number of functions ``g`` that are held out for
            each function ``f``, in ``[1, num_functions - 1]``.
        split: ``'train'`` or ``'test'``.
        scratchpad: If ``True``, the batch has the key ``'scratchpad'``,
            the token of the intermediate symbol ``f(x)``.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid, or at sampling if
            ``length`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import function_composition
    >>> train = function_composition()
    >>> test = function_composition(split="test")
    >>> test.sample(4, sizes={"time": 6}, rng=1)["input"].shape
    torch.Size([4, 6])

    ```
    """
    for name, value in (("num_symbols", num_symbols), ("num_functions", num_functions)):
        validate_int(value, name=name)
        validate_ge(value, 2, name=name)
    validate_int(num_held_out, name="num_held_out")
    validate_range(num_held_out, 1, num_functions - 1, name="num_held_out")
    validate_in(split, _SPLITS, name="split")
    num_symbols = int(num_symbols)
    num_functions = int(num_functions)
    num_held_out = int(num_held_out)
    pairs = _make_pairs(num_functions, num_held_out, split)
    variables = {
        "steps": Arange(),
        "symbol": Integer(0, num_symbols),
        "pair": Integer(0, len(pairs)),
        "functions": shared(Permutation(num_symbols, shape=(num_functions,))),
        "tokens": composition_tokens(
            "steps",
            "symbol",
            "pair",
            "functions",
            pairs=pairs,
            num_symbols=num_symbols,
            num_functions=num_functions,
        ),
        ct.INPUT: Select(0)("tokens"),
        ct.TARGET: Select(1)("tokens"),
    }
    outputs = [ct.INPUT, ct.TARGET]
    roles = {"input": "input", "target": "target"}
    if scratchpad:
        variables["scratchpad"] = composition_steps(
            "symbol", "pair", "functions", pairs=pairs, num_symbols=num_symbols
        )
        outputs.append("scratchpad")
        roles["scratchpad"] = "target"
    return Model(variables, outputs=outputs, roles=roles)
