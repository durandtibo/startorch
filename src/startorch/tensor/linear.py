r"""Contain the generator of linear sequences."""

from __future__ import annotations

__all__ = ["Linear"]

from typing import TYPE_CHECKING

from startorch.core.generator import Generator, generate_tensor
from startorch.core.rng import split
from startorch.tensor.base import resolve_parameter
from startorch.utils.tensor import linear

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Linear(Generator):
    r"""Implement a tensor generator that computes ``slope * value +
    intercept`` elementwise.

    Args:
        value: A tensor generator or its configuration.
        slope: A tensor generator or its configuration.
        intercept: A tensor generator or its configuration.

    Raises:
        TypeError: if ``value``, ``slope`` or ``intercept`` does not give a
            tensor generator.
        ValueError: if a constant ``slope`` or ``intercept`` is not
            finite.

    Example usage:

    ```pycon

    >>> from startorch.sequence import Arange
    >>> from startorch.tensor import Linear
    >>> generator = Linear(value=Arange(), slope=2.0, intercept=1.0)
    >>> generator.generate((2, 4))
    tensor([[1., 3., 5., 7.],
            [1., 3., 5., 7.]])

    ```
    """

    def __init__(
        self,
        value: Generator | dict | float,
        slope: Generator | dict | float,
        intercept: Generator | dict | float,
    ) -> None:
        super().__init__()
        self._value = Generator.resolve_tensor(value)
        self._slope = resolve_parameter(slope, "slope")
        self._intercept = resolve_parameter(intercept, "intercept")

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        streams = split(rng, ["value", "slope", "intercept"])
        value = generate_tensor(self._value, size, rng=streams["value"])
        slope = generate_tensor(self._slope, size, rng=streams["slope"])
        return linear(
            value, slope, generate_tensor(self._intercept, size, rng=streams["intercept"])
        )
