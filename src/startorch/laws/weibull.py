r"""Contain the Weibull law."""

from __future__ import annotations

__all__ = ["Weibull"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import Law, Truncation
from startorch.utils.domain import POSITIVE, Domain
from startorch.utils.standard import EXPONENTIAL

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys

    Parameter = Expr | str | float | torch.Tensor | list | dict


class Weibull(Law):
    r"""Implement the Weibull law.

    Args:
        concentration: The shape parameter, greater than 0.
        scale: The scale, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import Weibull
    >>> Weibull(concentration=2.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"concentration": POSITIVE, "scale": POSITIVE}

    noise_kind = "uniform"

    def __init__(
        self,
        concentration: Parameter = 1.0,
        scale: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, concentration=concentration, scale=scale)

    @override
    def noise(self, shape: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        # the inverse of the distribution function
        return torch.log1p(-keys.uniform(shape)).neg()

    @override
    def transform(
        self, noise: torch.Tensor, concentration: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        return scale * noise.pow(concentration.reciprocal())

    @override
    def log_prob(
        self, value: torch.Tensor, concentration: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        law = torch.distributions.Weibull(scale, concentration, validate_args=False)
        return law.log_prob(value).where(value >= 0, -torch.inf)

    @override
    def truncation(self, concentration: torch.Tensor, scale: torch.Tensor) -> Truncation:
        return Truncation(
            EXPONENTIAL,
            lambda x: (x.clamp(min=0) / scale).pow(concentration),
            lambda z: scale * z.pow(concentration.reciprocal()),
        )
