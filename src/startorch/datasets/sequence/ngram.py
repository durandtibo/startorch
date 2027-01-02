r"""Contain the token sequences of an n-gram model."""

from __future__ import annotations

__all__ = ["NGramCdf", "ngram", "ngram_tokens"]

import torch
from coola.validation import validate_finite, validate_ge, validate_gt, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import shared
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.op import Op, op
from startorch.core.var import Var
from startorch.laws import Integer, Normal, Uniform
from startorch.ops import Select


class NGramCdf(Op):
    r"""Implement the operation that computes the cumulative
    probabilities of the next token from the logits of an n-gram model:
    ``cumsum(softmax(concentration * logits))``.

    Args:
        concentration: The scale of the logits.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.ngram import NGramCdf
    >>> NGramCdf(1.0).apply(torch.zeros(1, 1, 4))
    tensor([[[0.2500, 0.5000, 0.7500, 1.0000]]])

    ```
    """

    def __init__(self, concentration: float) -> None:
        super().__init__()
        self._concentration = concentration

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        (logits,) = inputs
        return (self._concentration * logits).softmax(dim=-1).cumsum(dim=-1)

    @override
    def infer(self, *variables: Var) -> Var:
        return Var("float", variables[0].shape)


def _infer_ngram_tokens(*_variables: Var, num_tokens: int) -> Var:
    r"""Describe the output of ``ngram_tokens``.

    Returns:
        The description of the tokens of a step.
    """
    return Var("int", (2,), categories=num_tokens)


@op(infer=_infer_ngram_tokens, axis="time")
def ngram_tokens(
    uniform: torch.Tensor,
    context: torch.Tensor,
    first: torch.Tensor,
    cdf: torch.Tensor,
    *,
    num_tokens: int,
) -> torch.Tensor:
    r"""Implement the operation that samples the tokens of an n-gram
    model, one by one in a Python loop.

    The inputs are values uniform in ``[0, 1)`` of shape
    ``(num_examples, length)``, then, repeated over time, the index of
    the previous tokens before the sequence, a value uniform in
    ``[0, 1)`` for the first token and the cumulative probabilities of
    the next token after each context, of shape
    ``(num_tokens ** order, num_tokens)``. The output has the shape
    ``(num_examples, length, 2)``: the tokens and the next tokens.

    Args:
        uniform: The values described above.
        context: The values described above.
        first: The values described above.
        cdf: The values described above.
        num_tokens: The number of tokens.

    Returns:
        The tokens.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.sequence.ngram import ngram_tokens
    >>> cdf = torch.tensor([[0.0, 1.0], [1.0, 1.0]]).expand(1, 3, 2, 2)
    >>> context = torch.zeros(1, 3, dtype=torch.long)
    >>> ngram_tokens.apply(torch.zeros(1, 3), context, torch.zeros(1, 3), cdf, num_tokens=2)[..., 0]
    tensor([[1, 0, 1]])

    ```
    """
    batch_size, length = uniform.shape
    uniform = torch.cat([first[:, :1], uniform], dim=1)[:, : length + 1]
    if not length:
        return context.new_zeros(batch_size, 0, 2)
    context = context[:, 0]
    tokens = torch.zeros_like(uniform, dtype=torch.long)
    # the table of each example, which is repeated over time
    cdf = cdf[:, 0]
    examples = torch.arange(batch_size, device=uniform.device)
    num_contexts = cdf.shape[1]
    for t in range(length + 1):
        row = cdf[examples, context]
        token = (row <= uniform[:, t : t + 1]).sum(dim=1).clamp(max=num_tokens - 1)
        tokens[:, t] = token
        context = (context * num_tokens + token) % num_contexts
    return torch.stack([tokens[:, :-1], tokens[:, 1:]], dim=-1)


@recipe(difficulty=("order",), budget_ms=10.0, defaults={"time": 100})
def ngram(
    *,
    num_tokens: int = 16,
    order: int = 2,
    concentration: float = 2.0,
) -> Model:
    r"""Implement token sequences with a known law: an n-gram model.

    The probability of a token depends on the ``order`` previous ones,
    through a table of shape ``(num_tokens ** order, num_tokens)`` shared
    by the examples of a task: ``softmax(concentration * z)`` with
    standard Normal ``z``. The ``order`` tokens before a sequence are uniform and are not
    returned. ``input`` is the tokens of a sequence and ``target`` the
    next token at each step. The tokens are sampled one by one in a
    Python loop.

    Difficulty: ``order``, the number of tokens that the next one
    depends on.

    Args:
        num_tokens: The number of tokens, at least 2.
        order: The number of previous tokens, at least 1. The table has
            at most 1 million values.
        concentration: The scale of the logits, finite and greater than
            0. A larger value makes the next token easier to predict.

    Raises:
        TypeError: if a parameter has not the right type.
        ValueError: if a parameter is not in its range or the table is
            too large.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import ngram
    >>> ngram(num_tokens=5, order=2).sample(2, sizes={"time": 6}, rng=1)
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """
    for name, value, low in (("num_tokens", num_tokens, 2), ("order", order, 1)):
        validate_int(value, name=name)
        validate_ge(value, low, name=name)
    validate_finite(concentration, name="concentration")
    validate_gt(concentration, 0, name="concentration")
    # the order is checked first to not compute a huge power
    if order > 20 or num_tokens ** (order + 1) > 1_000_000:
        msg = (
            f"The table of `num_tokens`={num_tokens} and `order`={order} "
            "has more than 1000000 values"
        )
        raise ValueError(msg)
    num_tokens = int(num_tokens)
    order = int(order)
    concentration = float(concentration)
    variables = {
        "logits": shared(Normal(shape=(num_tokens**order, num_tokens))),
        "cdf": NGramCdf(concentration)("logits"),
        "context": Integer(0, num_tokens**order),
        "first": Uniform(),
        "uniform": Uniform(axes="time"),
        "tokens": ngram_tokens("uniform", "context", "first", "cdf", num_tokens=num_tokens),
        ct.INPUT: Select(0)("tokens"),
        ct.TARGET: Select(1)("tokens"),
    }
    return Model(
        variables, outputs=[ct.INPUT, ct.TARGET], roles={"input": "input", "target": "target"}
    )
