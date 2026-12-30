r"""Contain the transformer that applies an elementwise function."""

from __future__ import annotations

__all__ = ["UNARY_OPS", "Unary"]

from typing import TYPE_CHECKING

import torch

from startorch.transformer.base import TensorTransformer

if TYPE_CHECKING:
    from collections.abc import Callable


UNARY_OPS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "abs": torch.abs,
    "acosh": torch.acosh,
    "asinh": torch.asinh,
    "atanh": torch.atanh,
    "ceil": torch.ceil,
    "cos": torch.cos,
    "cosh": torch.cosh,
    "exp": torch.exp,
    "expm1": torch.expm1,
    "floor": torch.floor,
    "frac": torch.frac,
    "log": torch.log,
    "log1p": torch.log1p,
    "neg": torch.neg,
    "rsqrt": torch.rsqrt,
    "sigmoid": torch.sigmoid,
    "sin": torch.sin,
    "sinc": torch.sinc,
    "sinh": torch.sinh,
    "sqrt": torch.sqrt,
    "tan": torch.tan,
    "tanh": torch.tanh,
}
r"""The elementwise functions that ``Unary`` can apply."""


class Unary(TensorTransformer):
    r"""Implement a tensor transformer that applies an elementwise function
    without argument.

    Args:
        op: The name of the function, a key of ``UNARY_OPS``.

    Raises:
        ValueError: if ``op`` is not a key of ``UNARY_OPS``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer import Unary
    >>> transformer = Unary("abs")
    >>> transformer.transform(torch.tensor([-2.0, 1.0]))
    tensor([2., 1.])

    ```
    """

    def __init__(self, op: str) -> None:
        super().__init__()
        if op not in UNARY_OPS:
            msg = f"Incorrect operation: {op!r}. The valid operations are: {sorted(UNARY_OPS)}"
            raise ValueError(msg)
        self._op = op

    def transform(
        self,
        tensor: torch.Tensor,
        *,
        rng: torch.Generator | None = None,  # noqa: ARG002
    ) -> torch.Tensor:
        return UNARY_OPS[self._op](tensor)
