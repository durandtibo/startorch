r"""Contain the transformer that combines two keys."""

from __future__ import annotations

__all__ = ["BINARY_OPS", "Binary"]

from typing import TYPE_CHECKING

import torch

from startorch.transformer.base import ExampleTransformer
from startorch.transformer.utils import add_item, check_input_keys

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable


BINARY_OPS: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
    "add": torch.add,
    "div": torch.div,
    "fmod": torch.fmod,
    "mul": torch.mul,
    "sub": torch.sub,
}
r"""The operations that ``Binary`` can apply."""


class Binary(ExampleTransformer):
    r"""Implement a transformer that computes ``op(left, right)`` with the
    values of two keys.

    Args:
        op: The name of the operation, a key of ``BINARY_OPS``.
        left: The key of the first operand.
        right: The key of the second operand.
        output: The key of the output tensor.
        exist_ok: If ``False``, an exception is raised if the output key
            already exists.

    Raises:
        ValueError: if ``op`` is not a key of ``BINARY_OPS``.
        KeyError: if an input key is missing, or if the output key exists
            and ``exist_ok`` is ``False``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer.example import Binary
    >>> transformer = Binary("sub", left="a", right="b", output="c")
    >>> transformer.transform({"a": torch.tensor([3.0]), "b": torch.tensor([1.0])})
    {'a': tensor([3.]), 'b': tensor([1.]), 'c': tensor([2.])}

    ```
    """

    def __init__(self, op: str, left: str, right: str, output: str, exist_ok: bool = False) -> None:
        super().__init__()
        if op not in BINARY_OPS:
            msg = f"Incorrect operation: {op!r}. The valid operations are: {sorted(BINARY_OPS)}"
            raise ValueError(msg)
        self._op = op
        self._left = left
        self._right = right
        self._output = output
        self._exist_ok = exist_ok

    def transform(
        self,
        data: dict[Hashable, torch.Tensor],
        *,
        rng: torch.Generator | None = None,  # noqa: ARG002
    ) -> dict[Hashable, torch.Tensor]:
        check_input_keys(data=data, keys=[self._left, self._right])
        data = data.copy()
        add_item(
            data=data,
            key=self._output,
            value=BINARY_OPS[self._op](data[self._left], data[self._right]),
            exist_ok=self._exist_ok,
        )
        return data
