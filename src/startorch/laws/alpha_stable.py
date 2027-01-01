r"""Contain the stable law."""

from __future__ import annotations

__all__ = ["AlphaStable"]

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


class AlphaStable(Law):
    r"""Implement the stable law of Lévy, with the parameterization
    ``S1``.

    It is sampled with the method of Chambers, Mallows and Stuck. It has
    no density in closed form. Its cumulative sum is a Lévy flight:
    ``ops.Cumsum()(AlphaStable(1.5, axes="time"))``.

    Args:
        alpha: The index of stability, in ``(0, 2]``. 2 gives the normal
            law of variance ``2 * scale**2``, 1 without skewness the
            Cauchy law. The variance is infinite below 2, so values
            can be very large, or infinite for a small ``alpha``.
        skewness: The skewness, in ``[-1, 1]``.
        loc: The location.
        scale: The scale, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import AlphaStable
    >>> AlphaStable(1.5).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {
        "alpha": Domain(low=0.0, high=2.0, low_inclusive=False),
        "skewness": Domain(low=-1.0, high=1.0),
        "loc": REAL,
        "scale": POSITIVE,
    }

    def __init__(
        self,
        alpha: Parameter,
        skewness: Parameter = 0.0,
        loc: Parameter = 0.0,
        scale: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(
            shape=shape, axes=axes, alpha=alpha, skewness=skewness, loc=loc, scale=scale
        )

    @override
    def noise(self, shape: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        # a uniform angle in (-pi / 2, pi / 2) and a standard exponential value
        uniform = torch.stack([keys.fork(name).uniform(shape) for name in ("v", "w")], dim=-1)
        eps = torch.finfo(uniform.dtype).eps
        uniform = uniform.clamp(eps, 1.0 - eps)
        return torch.stack([math.pi * (uniform[..., 0] - 0.5), -uniform[..., 1].log()], dim=-1)

    @override
    def transform(
        self,
        noise: torch.Tensor,
        alpha: torch.Tensor,
        skewness: torch.Tensor,
        loc: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        angle, weight = noise.unbind(dim=-1)
        one = alpha == 1
        # the general formula, with an index that is not 1
        index = torch.where(one, 0.5, alpha)
        tangent = skewness * torch.tan(0.5 * math.pi * index)
        shifted = index * (angle + torch.atan(tangent) / index)
        general = (
            (1.0 + tangent.square()) ** (0.5 / index)
            * torch.sin(shifted)
            / angle.cos() ** (1.0 / index)
            * ((angle - shifted).cos().clamp_min(0.0) / weight) ** ((1.0 - index) / index)
        )
        # the limit for an index of 1
        half = 0.5 * math.pi + skewness * angle
        log = torch.log(0.5 * math.pi * weight * angle.cos() / half)
        limit = (half * angle.tan() - skewness * log) / (0.5 * math.pi)
        shift = loc + one * skewness * scale * scale.log() / (0.5 * math.pi)
        return shift + scale * torch.where(one, limit, general)
