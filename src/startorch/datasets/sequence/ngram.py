r"""Contain the token sequences of an n-gram model."""

from __future__ import annotations

__all__ = ["NGram", "NGramTokens"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.random import make_torch_generator
from coola.validation import validate_finite, validate_ge, validate_gt, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.datasets.base import DatasetModel
from startorch.datasets.sequence.utils import TokenOp
from startorch.laws import Integer, Uniform
from startorch.ops import Select

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.stream import Stream


class NGramTokens(TokenOp):
    r"""Implement the operation that samples the tokens of an n-gram
    model, one by one in a Python loop.

    The inputs are values uniform in ``[0, 1)`` of shape
    ``(num_examples, length)``, then, repeated over time, the index of
    the previous tokens before the sequence and a value uniform in
    ``[0, 1)`` for the first token. The output has the shape
    ``(num_examples, length, 2)``: the tokens and the next tokens.

    Args:
        cdf: The cumulative probabilities of the next token after each
            context, of shape ``(num_tokens ** order, num_tokens)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.ngram import NGramTokens
    >>> op = NGramTokens(torch.tensor([[0.0, 1.0], [1.0, 1.0]]))
    >>> context = torch.zeros(1, 3, dtype=torch.long)
    >>> op.apply(torch.zeros(1, 3), context, torch.zeros(1, 3))[..., 0]
    tensor([[1, 0, 1]])

    ```
    """

    num_inputs: ClassVar[int | None] = 3

    def __init__(self, cdf: torch.Tensor) -> None:
        super().__init__(num_columns=2, num_tokens=cdf.shape[1])
        self._cdf = cdf

    @override
    def forward(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        uniform, context, first = inputs
        batch_size, length = uniform.shape
        cdf = self._cdf.to(uniform.device)
        uniform = torch.cat([first[:, :1], uniform], dim=1)[:, : length + 1]
        if not length:
            return context.new_zeros(batch_size, 0, 2)
        context = context[:, 0]
        tokens = torch.zeros_like(uniform, dtype=torch.long)
        num_contexts = cdf.shape[0]
        for t in range(length + 1):
            row = cdf[context]
            token = (row <= uniform[:, t : t + 1]).sum(dim=1).clamp(max=self._num_tokens - 1)
            tokens[:, t] = token
            context = (context * self._num_tokens + token) % num_contexts
        return torch.stack([tokens[:, :-1], tokens[:, 1:]], dim=-1)


class NGram(DatasetModel):
    r"""Implement token sequences with a known law: an n-gram model.

    The probability of a token depends on the ``order`` previous ones,
    through a table of shape ``(num_tokens ** order, num_tokens)`` drawn
    from ``seed``: ``softmax(concentration * z)`` with standard Normal
    ``z``. The ``order`` tokens before a sequence are uniform and are not
    returned. ``input`` is the tokens of a sequence and ``target`` the
    next token at each step. The tokens are sampled one by one in a
    Python loop.

    Args:
        num_tokens: The number of tokens, at least 2.
        order: The number of previous tokens, at least 1. The table has
            at most 1 million values.
        concentration: The scale of the logits, finite and greater than
            0. A larger value makes the next token easier to predict.
        seed: The seed of the table.

    Raises:
        TypeError: if a parameter has not the right type.
        ValueError: if a parameter is not in its range or the table is
            too large.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import NGram
    >>> NGram(num_tokens=5, order=2, seed=1).sample(2, length=6, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    def __init__(
        self,
        *,
        num_tokens: int = 16,
        order: int = 2,
        concentration: float = 2.0,
        seed: int,
    ) -> None:
        for name, value, low in (("num_tokens", num_tokens, 2), ("order", order, 1)):
            validate_int(value, name=name)
            validate_ge(value, low, name=name)
        validate_finite(concentration, name="concentration")
        validate_gt(concentration, 0, name="concentration")
        validate_int(seed, name="seed")
        # the order is checked first to not compute a huge power
        if order > 20 or num_tokens ** (order + 1) > 1_000_000:
            msg = (
                f"The table of `num_tokens`={num_tokens} and `order`={order} "
                "has more than 1000000 values"
            )
            raise ValueError(msg)
        super().__init__(
            num_tokens=int(num_tokens),
            order=int(order),
            concentration=float(concentration),
            seed=int(seed),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_tokens, order = self._args["num_tokens"], self._args["order"]
        logits = torch.randn(
            num_tokens**order,
            num_tokens,
            generator=make_torch_generator(self._args["seed"]),
            device="cpu",
        )
        cdf = (self._args["concentration"] * logits).softmax(dim=1).cumsum(dim=1)
        variables = {
            "context": Integer(0, num_tokens**order),
            "first": Uniform(),
            "uniform": Uniform(time=True),
            "tokens": NGramTokens(cdf)("uniform", "context", "first"),
            ct.INPUT: Select(0)("tokens"),
            ct.TARGET: Select(1)("tokens"),
        }
        return variables, [ct.INPUT, ct.TARGET]
