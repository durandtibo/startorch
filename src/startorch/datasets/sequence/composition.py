r"""Contain the task of the composition of functions, whose test split
has pairs of functions that the training split does not have."""

from __future__ import annotations

__all__ = ["CompositionTokens", "FunctionComposition"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.random import make_torch_generator
from coola.validation import validate_ge, validate_in, validate_int, validate_range
from typing_extensions import override

from startorch import constants as ct
from startorch.datasets.base import DatasetModel
from startorch.datasets.sequence.utils import TokenOp, check_length
from startorch.laws import Integer
from startorch.ops import Select
from startorch.processes import Arange

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

# the tokens that are not symbols or functions
_BLANK = 0
_EQUALS = 1
_NUM_SPECIAL = 2

_SPLITS = ("train", "test")


class CompositionTokens(TokenOp):
    r"""Implement the operation that makes the input and the target of the
    composition of two functions.

    The inputs are the time steps, of shape
    ``(num_examples, length)``, then, repeated over time, the symbol and
    the index of the pair of functions, both of the same shape. The
    output has the shape ``(num_examples, length, 2)``: input and target.

    Args:
        functions: The value of each function on each symbol, of shape
            ``(num_functions, num_symbols)``.
        pairs: The pairs ``(first, second)`` of functions that can be
            drawn, of shape ``(num_pairs, 2)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.composition import CompositionTokens
    >>> op = CompositionTokens(torch.tensor([[1, 0], [0, 1]]), torch.tensor([[0, 1]]))
    >>> steps = torch.arange(4).view(1, 4)
    >>> op.apply(steps, torch.zeros(1, 4).long(), torch.zeros(1, 4).long())[0].tolist()
    [[2, 0], [4, 0], [5, 0], [1, 3]]

    ```
    """

    num_inputs: ClassVar[int | None] = 3

    def __init__(self, functions: torch.Tensor, pairs: torch.Tensor) -> None:
        num_functions, num_symbols = functions.shape
        super().__init__(num_columns=2, num_tokens=_NUM_SPECIAL + num_symbols + num_functions)
        self._functions = functions
        self._pairs = pairs

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        steps, symbol, pair = inputs
        check_length(steps.shape[1], 4)
        functions = self._functions.to(steps.device)
        num_symbols = functions.shape[1]
        symbol = symbol[:, 0]
        first, second = self._pairs.to(steps.device)[pair[:, 0]].unbind(dim=-1)
        tokens = steps.new_full(steps.shape, _BLANK)
        tokens[:, 0] = symbol + _NUM_SPECIAL
        tokens[:, 1] = first + _NUM_SPECIAL + num_symbols
        tokens[:, 2] = second + _NUM_SPECIAL + num_symbols
        tokens[:, 3] = _EQUALS
        target = steps.new_full(steps.shape, _BLANK)
        target[:, 3] = functions[second, functions[first, symbol]] + _NUM_SPECIAL
        return torch.stack([tokens, target], dim=-1)


class FunctionComposition(DatasetModel):
    r"""Implement the composition of two functions, a task to study
    compositional generalization.

    The functions are random permutations of the symbols, drawn from
    ``seed``. ``input`` is a symbol ``x``, a function ``f``, a function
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

    Args:
        num_symbols: The number of symbols, at least 2.
        num_functions: The number of functions, at least 2.
        num_held_out: The number of functions ``g`` that are held out for
            each function ``f``, in ``[1, num_functions - 1]``.
        split: ``'train'`` or ``'test'``.
        seed: The seed of the functions. The two splits of a task need the
            same seed.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid, or at sampling if
            ``length`` is too short.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import FunctionComposition
    >>> train = FunctionComposition(seed=1)
    >>> test = FunctionComposition(split="test", seed=1)
    >>> test.sample(4, sizes={"time": 6}, rng=1)["input"].shape
    torch.Size([4, 6])

    ```
    """

    def __init__(
        self,
        *,
        num_symbols: int = 8,
        num_functions: int = 6,
        num_held_out: int = 1,
        split: str = "train",
        seed: int,
    ) -> None:
        for name, value in (("num_symbols", num_symbols), ("num_functions", num_functions)):
            validate_int(value, name=name)
            validate_ge(value, 2, name=name)
        validate_int(num_held_out, name="num_held_out")
        validate_range(num_held_out, 1, num_functions - 1, name="num_held_out")
        validate_in(split, _SPLITS, name="split")
        validate_int(seed, name="seed")
        super().__init__(
            num_symbols=int(num_symbols),
            num_functions=int(num_functions),
            num_held_out=int(num_held_out),
            split=split,
            seed=int(seed),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_symbols = self._args["num_symbols"]
        pairs = self._make_pairs()
        variables = {
            "steps": Arange(),
            "symbol": Integer(0, num_symbols),
            "pair": Integer(0, len(pairs)),
            "tokens": CompositionTokens(self._make_functions(), pairs)("steps", "symbol", "pair"),
            ct.INPUT: Select(0)("tokens"),
            ct.TARGET: Select(1)("tokens"),
        }
        return variables, [ct.INPUT, ct.TARGET]

    def _make_functions(self) -> torch.Tensor:
        r"""Draw the functions from the seed.

        Returns:
            The value of each function on each symbol, of shape
                ``(num_functions, num_symbols)``.
        """
        generator = make_torch_generator(self._args["seed"])
        return torch.stack(
            [
                torch.randperm(self._args["num_symbols"], generator=generator, device="cpu")
                for _ in range(self._args["num_functions"])
            ]
        )

    def _make_pairs(self) -> torch.Tensor:
        r"""Make the pairs of functions of the split.

        Returns:
            The pairs, of shape ``(num_pairs, 2)``.
        """
        num_functions = self._args["num_functions"]
        indices = torch.arange(num_functions, device="cpu")
        pairs = torch.cartesian_prod(indices, indices)
        held_out = pairs.sum(dim=1) % num_functions < self._args["num_held_out"]
        return pairs[held_out if self._args["split"] == "test" else ~held_out]
