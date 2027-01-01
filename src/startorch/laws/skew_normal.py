r"""Contain the skew normal law."""

from __future__ import annotations

__all__ = ["SkewNormal"]

import math
from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import Law
from startorch.utils.domain import POSITIVE, REAL, Domain

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys

    Parameter = Expr | str | float | torch.Tensor | list | dict


class SkewNormal(Law):
    r"""Implement the skew normal law.

    Args:
        loc: The location.
        scale: The scale, greater than 0.
        skewness: The slant, positive for a long upper tail. 0 gives the
            normal law.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import SkewNormal
    >>> SkewNormal(skewness=4.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"loc": REAL, "scale": POSITIVE, "skewness": REAL}

    def __init__(
        self,
        loc: Parameter = 0.0,
        scale: Parameter = 1.0,
        skewness: Parameter = 0.0,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, loc=loc, scale=scale, skewness=skewness)

    @override
    def noise(self, shape: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        # two independent standard normal values per value
        return torch.stack([keys.fork(name).normal(shape) for name in ("half", "full")], dim=-1)

    @override
    def transform(
        self,
        noise: torch.Tensor,
        loc: torch.Tensor,
        scale: torch.Tensor,
        skewness: torch.Tensor,
    ) -> torch.Tensor:
        delta = skewness / torch.hypot(skewness, torch.ones_like(skewness))
        z = delta * noise[..., 0].abs() + (1.0 - delta.square()).sqrt() * noise[..., 1]
        return loc + scale * z

    @override
    def log_prob(
        self,
        value: torch.Tensor,
        loc: torch.Tensor,
        scale: torch.Tensor,
        skewness: torch.Tensor,
    ) -> torch.Tensor:
        z = (value - loc) / scale
        normal = -0.5 * z.square() - 0.5 * math.log(2.0 * math.pi)
        return math.log(2.0) + normal + torch.special.log_ndtr(skewness * z) - scale.log()
