r"""Contain the Uniform law."""

from __future__ import annotations

__all__ = ["Uniform"]

import math
from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import Law
from startorch.utils.domain import REAL, Domain

if TYPE_CHECKING:
    from startorch.core.expr import Expr


class Uniform(Law):
    r"""Implement the uniform law on ``[low, high)``.

    Args:
        low: The lower bound.
        high: The upper bound, at least ``low``.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant bound is not finite, ``low`` is higher
            than ``high`` or ``high - low`` is not finite.

    Example usage:

    ```pycon

    >>> from startorch.laws import Uniform
    >>> Uniform(2.0, 3.0).sample(4, rng=1).shape
    torch.Size([4])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"low": REAL, "high": REAL}

    def __init__(
        self,
        low: Expr | str | float | torch.Tensor | dict = 0.0,
        high: Expr | str | float | torch.Tensor | dict = 1.0,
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
        return low + noise * (high - low)

    @override
    def log_prob(self, value: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        inside = (value >= low) & (value <= high)
        return torch.where(inside, -torch.log(high - low), -math.inf)

    @override
    def relations(self, low: torch.Tensor, high: torch.Tensor) -> list[tuple[torch.Tensor, str]]:
        return [
            ((low <= high).all(), "`low` has to be lower or equal to `high`"),
            (torch.isfinite(high - low).all(), "`high - low` has to be finite"),
        ]
