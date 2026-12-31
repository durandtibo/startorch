r"""Contain the example generator of token sequences of an n-gram
model."""

from __future__ import annotations

__all__ = ["NGram"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.random import make_torch_generator
from coola.validation import validate_finite, validate_ge, validate_gt, validate_int

from startorch import constants as ct
from startorch.core.rng import split
from startorch.example.base import ExampleGenerator
from startorch.utils.device import get_device

if TYPE_CHECKING:
    from startorch.utils.typing import Size


class NGram(ExampleGenerator):
    r"""Implement an example generator of token sequences with a known
    law: an n-gram model.

    The probability of a token depends on the ``order`` previous ones,
    through a table of shape ``(num_tokens ** order, num_tokens)`` drawn
    from ``seed`` at construction:
    ``softmax(concentration * z)`` with standard Normal ``z``. The
    ``order`` tokens before a sequence are uniform and are not returned.
    ``input`` is the tokens of a sequence and ``target`` the next token at
    each step. ``size`` is ``(batch_size, seq_len)``. The tokens are
    sampled one by one in a Python loop.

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
            too large, or at generation if ``size`` does not have 2
            dimensions.

    Example usage:

    ```pycon

    >>> from startorch.example import NGram
    >>> NGram(num_tokens=5, order=2).generate((2, 6))
    {'input': tensor([[...]]), 'target': tensor([[...]])}

    ```
    """

    _min_ndim: ClassVar[int] = 2

    def __init__(
        self,
        *,
        num_tokens: int = 16,
        order: int = 2,
        concentration: float = 2.0,
        seed: int = ct.DEFAULT_SEED,
    ) -> None:
        super().__init__()
        for name, value, low in (("num_tokens", num_tokens, 2), ("order", order, 1)):
            validate_int(value, name=name)
            validate_ge(value, low, name=name)
        validate_finite(concentration, name="concentration")
        validate_gt(concentration, 0, name="concentration")
        validate_int(seed, name="seed")
        self._num_tokens = int(num_tokens)
        self._order = int(order)
        self._concentration = float(concentration)
        self._seed = int(seed)
        # the order is checked first to not compute a huge power
        if self._order > 20 or self._num_tokens ** (self._order + 1) > 1_000_000:
            msg = (
                f"The table of `num_tokens`={num_tokens} and `order`={order} "
                "has more than 1000000 values"
            )
            raise ValueError(msg)
        logits = torch.randn(
            self._num_tokens**self._order,
            self._num_tokens,
            generator=make_torch_generator(self._seed),
            device="cpu",
        )
        self._cdf = (self._concentration * logits).softmax(dim=1).cumsum(dim=1)

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> dict[str, torch.Tensor]:
        if len(size) != 2:
            msg = f"`size` has to be (batch_size, seq_len) (received {tuple(size)})"
            raise ValueError(msg)
        batch_size, seq_len = size
        device = get_device(rng)
        cdf = self._cdf.to(device)
        streams = split(rng, ["context", "tokens"])
        context = torch.randint(
            self._num_tokens**self._order,
            (batch_size,),
            generator=streams["context"],
            device=device,
        )
        uniform = torch.rand(batch_size, seq_len + 1, generator=streams["tokens"], device=device)
        tokens = torch.zeros_like(uniform, dtype=torch.long)
        num_contexts = cdf.shape[0]
        for t in range(seq_len + 1):
            row = cdf[context]
            token = (row <= uniform[:, t : t + 1]).sum(dim=1).clamp(max=self._num_tokens - 1)
            tokens[:, t] = token
            context = (context * self._num_tokens + token) % num_contexts
        return {ct.INPUT: tokens[:, :-1], ct.TARGET: tokens[:, 1:]}
