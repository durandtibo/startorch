r"""Contain the generalized extreme value law."""

from __future__ import annotations

__all__ = ["GeneralizedExtremeValue"]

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


class GeneralizedExtremeValue(Law):
    r"""Implement the generalized extreme value law.

    A ``concentration`` of 0 gives the Gumbel law, a positive one a heavy
    upper tail (Fréchet) and a negative one a bounded upper tail
    (Weibull).

    Args:
        loc: The location.
        scale: The scale, greater than 0.
        concentration: The shape parameter.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import GeneralizedExtremeValue
    >>> GeneralizedExtremeValue(concentration=0.2).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"loc": REAL, "scale": POSITIVE, "concentration": REAL}

    noise_kind = "uniform"

    def __init__(
        self,
        loc: Parameter = 0.0,
        scale: Parameter = 1.0,
        concentration: Parameter = 0.0,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, loc=loc, scale=scale, concentration=concentration)

    @override
    def noise(self, shape: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        # a standard exponential value, which is infinite at 0
        uniform = keys.uniform(shape)
        return -uniform.clamp_min(torch.finfo(uniform.dtype).tiny).log()

    @override
    def transform(
        self,
        noise: torch.Tensor,
        loc: torch.Tensor,
        scale: torch.Tensor,
        concentration: torch.Tensor,
    ) -> torch.Tensor:
        log = noise.log()
        gumbel = concentration == 0
        safe = torch.where(gumbel, 1.0, concentration)
        z = torch.where(gumbel, -log, torch.expm1(-safe * log) / safe)
        return loc + scale * z

    @override
    def log_prob(
        self,
        value: torch.Tensor,
        loc: torch.Tensor,
        scale: torch.Tensor,
        concentration: torch.Tensor,
    ) -> torch.Tensor:
        z = (value - loc) / scale
        gumbel = concentration == 0
        safe = torch.where(gumbel, 1.0, concentration)
        inside = gumbel | (safe * z > -1)
        # -log of the exponential value that gives ``value``
        log = torch.where(gumbel, z, torch.log1p(torch.where(inside, safe * z, 0.0)) / safe)
        density = -(1.0 + concentration) * log - torch.exp(-log) - scale.log()
        return density.where(inside, -torch.inf)
