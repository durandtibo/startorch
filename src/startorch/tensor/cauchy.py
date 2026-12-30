r"""Contain the tensor generators of the Cauchy family."""

from __future__ import annotations

__all__ = ["Cauchy", "HalfCauchy"]

from typing import TYPE_CHECKING

from startorch.random import cauchy, half_cauchy
from startorch.tensor.base import TensorGenerator, check_constant, draw_float
from startorch.tensor.utils import check_constant_bounds
from startorch.utils.validation import check_positive

if TYPE_CHECKING:
    import torch


class Cauchy(TensorGenerator):
    r"""Implement a tensor generator that samples values from a Cauchy distribution.

    Each parameter is a number, a tensor generator or the
    configuration of a tensor generator. The distribution is truncated
    if ``min_value`` or ``max_value`` is given.

    Args:
        loc: The location of the distribution.
        scale: The scale, greater than 0.
        min_value: The optional minimum value.
        max_value: The optional maximum value.

    Raises:
        ValueError: if ``scale`` is not greater than 0 or if ``min_value`` is higher than
            ``max_value``.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Cauchy
    >>> generator = Cauchy(loc=0.0, scale=1.0, min_value=-2.0, max_value=2.0)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        loc: TensorGenerator | dict | float = 0.0,
        scale: TensorGenerator | dict | float = 1.0,
        min_value: TensorGenerator | dict | float | None = None,
        max_value: TensorGenerator | dict | float | None = None,
    ) -> None:
        super().__init__()
        self._loc = TensorGenerator.resolve(loc)
        self._scale = TensorGenerator.resolve(scale)
        self._min_value = None if min_value is None else TensorGenerator.resolve(min_value)
        self._max_value = None if max_value is None else TensorGenerator.resolve(max_value)
        check_constant(self._scale, check_positive, "scale")
        check_constant_bounds(self._min_value, self._max_value)

    def generate(
        self, size: tuple[int, ...], *, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        loc = draw_float(self._loc, size, rng)
        scale = draw_float(self._scale, size, rng)
        return cauchy(
            loc,
            scale,
            min_value=draw_float(self._min_value, size, rng),
            max_value=draw_float(self._max_value, size, rng),
            rng=rng,
        )


class HalfCauchy(TensorGenerator):
    r"""Implement a tensor generator that samples values from a half-Cauchy distribution.

    Each parameter is a number, a tensor generator or the
    configuration of a tensor generator. The distribution is truncated
    if ``min_value`` or ``max_value`` is given.

    Args:
        scale: The scale, greater than 0.
        min_value: The optional minimum value.
        max_value: The optional maximum value.

    Raises:
        ValueError: if ``scale`` is not greater than 0 or if the bounds are not valid.

    Example usage:

    ```pycon

    >>> from startorch.tensor import HalfCauchy
    >>> generator = HalfCauchy(scale=1.0, max_value=4.0)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        scale: TensorGenerator | dict | float = 1.0,
        min_value: TensorGenerator | dict | float | None = None,
        max_value: TensorGenerator | dict | float | None = None,
    ) -> None:
        super().__init__()
        self._scale = TensorGenerator.resolve(scale)
        self._min_value = None if min_value is None else TensorGenerator.resolve(min_value)
        self._max_value = None if max_value is None else TensorGenerator.resolve(max_value)
        check_constant(self._scale, check_positive, "scale")
        check_constant_bounds(self._min_value, self._max_value)

    def generate(
        self, size: tuple[int, ...], *, rng: torch.Generator | None = None
    ) -> torch.Tensor:
        scale = draw_float(self._scale, size, rng)
        return half_cauchy(
            scale,
            min_value=draw_float(self._min_value, size, rng),
            max_value=draw_float(self._max_value, size, rng),
            rng=rng,
        )
