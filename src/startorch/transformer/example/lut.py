r"""Contain the lookup table transformer."""

from __future__ import annotations

from coola.utils.tensor import to_tensor
from coola.validation import validate_isinstance

__all__ = ["Lut"]

from typing import TYPE_CHECKING

from startorch.transformer.base import ExampleTransformer
from startorch.transformer.utils import add_item, validate_keys

if TYPE_CHECKING:
    from collections.abc import Sequence

    import torch


class Lut(ExampleTransformer):
    r"""Implement a transformer that reads values in a lookup table.

    Args:
        weights: The lookup table.
        index: The key of the indices.
        output: The key of the output tensor.
        exist_ok: If ``False``, an exception is raised if the output key
            already exists.

    Raises:
        KeyError: if an input key is missing, or if the output key exists
            and ``exist_ok`` is ``False``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer.example import Lut
    >>> transformer = Lut(torch.tensor([5.0, 4.0, 3.0]), index="index", output="value")
    >>> transformer.transform({"index": torch.tensor([2, 0])})
    {'index': tensor([2, 0]), 'value': tensor([3., 5.])}

    ```
    """

    def __init__(
        self,
        weights: torch.Tensor | Sequence[float],
        index: str,
        output: str,
        exist_ok: bool = False,
    ) -> None:
        super().__init__()
        self._weights = to_tensor(weights).clone()
        self._index = index
        self._output = output
        validate_isinstance(exist_ok, bool, name="exist_ok")
        self._exist_ok = exist_ok

    def transform(
        self,
        data: dict[str, torch.Tensor],
        *,
        rng: torch.Generator | None = None,  # noqa: ARG002
    ) -> dict[str, torch.Tensor]:
        validate_keys(data=data, keys=[self._index])
        data = data.copy()
        add_item(
            data=data,
            key=self._output,
            value=self._weights[data[self._index]],
            exist_ok=self._exist_ok,
        )
        return data
