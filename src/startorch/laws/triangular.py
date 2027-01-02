r"""Contain the triangular law."""

from __future__ import annotations

__all__ = ["Triangular"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import Law
from startorch.utils.domain import REAL, Domain

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys

    Parameter = Expr | str | float | torch.Tensor | list | dict


class Triangular(Law):
    r"""Implement the triangular law on ``[low, high]``.

    Args:
        low: The lower bound.
        high: The upper bound, greater than ``low``.
        mode: The value of maximum density, in ``[low, high]``.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not valid.

    Example usage:

    ```pycon

    >>> from startorch.laws import Triangular
    >>> Triangular(low=0.0, high=2.0, mode=0.5).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"low": REAL, "high": REAL, "mode": REAL}

    noise_kind = "uniform"

    def __init__(
        self,
        low: Parameter = 0.0,
        high: Parameter = 1.0,
        mode: Parameter = 0.5,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, low=low, high=high, mode=mode)

    @override
    def noise(self, shape: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        return keys.uniform(shape)

    @override
    def transform(
        self, noise: torch.Tensor, low: torch.Tensor, high: torch.Tensor, mode: torch.Tensor
    ) -> torch.Tensor:
        width = high - low
        # the inverse of the distribution function, on each side of the mode. The clamp keeps
        # the gradients finite when the mode is a bound.
        tiny = torch.finfo(width.dtype).tiny
        left = low + (noise * width * (mode - low)).clamp(min=tiny).sqrt()
        right = high - ((1.0 - noise) * width * (high - mode)).clamp(min=tiny).sqrt()
        return torch.where(noise * width < mode - low, left, right)

    @override
    def log_prob(
        self, value: torch.Tensor, low: torch.Tensor, high: torch.Tensor, mode: torch.Tensor
    ) -> torch.Tensor:
        left = (value - low) / (mode - low)
        right = (high - value) / (high - mode)
        # the height at the mode, when a side is empty
        height = torch.where(value < mode, left, right).where(value != mode, 1.0)
        density = (2.0 / (high - low) * height).log()
        return density.where((value >= low) & (value <= high), -torch.inf)

    @override
    def relations(
        self, low: torch.Tensor, high: torch.Tensor, mode: torch.Tensor
    ) -> list[tuple[torch.Tensor, str]]:
        return [
            ((low < high).all(), "`low` has to be lower than `high`"),
            (((low <= mode) & (mode <= high)).all(), "`mode` has to be between `low` and `high`"),
        ]
