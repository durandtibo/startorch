r"""Contain the linear transformer."""

from __future__ import annotations

from coola.validation import validate_isinstance

__all__ = ["Linear"]

from typing import TYPE_CHECKING

from startorch.transformer.base import ExampleTransformer
from startorch.transformer.utils import add_item, validate_keys
from startorch.utils.tensor import linear

if TYPE_CHECKING:
    import torch


class Linear(ExampleTransformer):
    r"""Implement a transformer that computes ``slope * value +
    intercept``.

    Args:
        value: The key of the input values.
        slope: The key of the slopes.
        intercept: The key of the intercepts.
        output: The key of the output tensor.
        exist_ok: If ``False``, an exception is raised if the output key
            already exists.

    Raises:
        KeyError: if an input key is missing, or if the output key exists
            and ``exist_ok`` is ``False``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.transformer.example import Linear
    >>> transformer = Linear(value="x", slope="a", intercept="b", output="y")
    >>> transformer.transform({"x": torch.tensor([2.0]), "a": torch.tensor([3.0]), "b": torch.tensor([1.0])})
    {'x': tensor([2.]), 'a': tensor([3.]), 'b': tensor([1.]), 'y': tensor([7.])}

    ```
    """

    def __init__(
        self, *, value: str, slope: str, intercept: str, output: str, exist_ok: bool = False
    ) -> None:
        super().__init__()
        self._value = value
        self._slope = slope
        self._intercept = intercept
        self._output = output
        validate_isinstance(exist_ok, bool, name="exist_ok")
        self._exist_ok = exist_ok

    def transform(
        self,
        data: dict[str, torch.Tensor],
        *,
        rng: torch.Generator | None = None,  # noqa: ARG002
    ) -> dict[str, torch.Tensor]:
        validate_keys(data=data, keys=[self._value, self._slope, self._intercept])
        data = data.copy()
        add_item(
            data=data,
            key=self._output,
            value=linear(data[self._value], data[self._slope], data[self._intercept]),
            exist_ok=self._exist_ok,
        )
        return data
