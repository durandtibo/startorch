r"""Contain the AsinhUniform law."""

from __future__ import annotations

__all__ = ["AsinhUniform"]

import math
from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import Law
from startorch.utils.domain import REAL, Domain

if TYPE_CHECKING:
    from startorch.core.expr import Expr


class AsinhUniform(Law):
    r"""Implement the law whose inverse hyperbolic sine is uniform, on
    ``[low, high]``.

    Args:
        low: The lower bound.
        high: The upper bound, at least ``low``.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant bound is not valid.

    Example usage:

    ```pycon

    >>> from startorch.laws import AsinhUniform
    >>> AsinhUniform(-100.0, 100.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"low": REAL, "high": REAL}

    def __init__(
        self,
        low: Expr | str | float | torch.Tensor | list | dict,
        high: Expr | str | float | torch.Tensor | list | dict,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, low=low, high=high)

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        return torch.rand(shape, generator=generator, device=device)

    @override
    def transform(self, noise: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        asinh_low = low.asinh()
        values = (noise * (high.asinh() - asinh_low) + asinh_low).sinh()
        return values.clamp(low, high)

    @override
    def log_prob(self, value: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        inside = (value >= low) & (value <= high)
        density = -(high.asinh() - low.asinh()).log() - 0.5 * torch.log1p(value * value)
        return torch.where(inside, density, -math.inf)

    @override
    def relations(self, low: torch.Tensor, high: torch.Tensor) -> list[tuple[torch.Tensor, str]]:
        return [((low <= high).all(), "`low` has to be lower or equal to `high`")]
