r"""Contain the chi-square law."""

from __future__ import annotations

__all__ = ["ChiSquare"]

import math
from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import RejectionLaw
from startorch.laws.samplers import log_standard_gamma
from startorch.utils.domain import POSITIVE, Domain

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys

    Parameter = Expr | str | float | torch.Tensor | list | dict


class ChiSquare(RejectionLaw):
    r"""Implement the chi-square law.

    Args:
        df: The number of degrees of freedom, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not valid.

    Example usage:

    ```pycon

    >>> from startorch.laws import ChiSquare
    >>> ChiSquare(df=3.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"df": POSITIVE}

    def __init__(
        self,
        df: Parameter,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, df=df)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        del shape  # the parameter has the shape of the values
        return 2.0 * log_standard_gamma(parameters[0] / 2.0, keys).exp()

    @override
    def log_prob(self, value: torch.Tensor, df: torch.Tensor) -> torch.Tensor:
        half = df / 2.0
        density = (
            torch.xlogy(half - 1.0, value) - value / 2.0 - half * math.log(2.0) - torch.lgamma(half)
        )
        return density.where(value >= 0, -torch.inf)
