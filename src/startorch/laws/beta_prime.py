r"""Contain the beta prime law."""

from __future__ import annotations

__all__ = ["BetaPrime"]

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


class BetaPrime(RejectionLaw):
    r"""Implement the beta prime law, also called the inverted beta law:
    ``scale * x / (1 - x)`` where ``x`` follows a beta law.

    Args:
        alpha: The first shape parameter, greater than 0.
        beta: The second shape parameter, greater than 0.
        scale: The scale, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not valid.

    Example usage:

    ```pycon

    >>> from startorch.laws import BetaPrime
    >>> BetaPrime(alpha=2.0, beta=3.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"alpha": POSITIVE, "beta": POSITIVE, "scale": POSITIVE}

    def __init__(
        self,
        alpha: Parameter = 1.0,
        beta: Parameter = 1.0,
        scale: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, alpha=alpha, beta=beta, scale=scale)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        del shape  # the parameters have the shape of the values
        alpha, beta, scale = parameters
        first = log_standard_gamma(alpha, keys.fork("first"))
        second = log_standard_gamma(beta, keys.fork("second"))
        # the ratio of the gamma values, which does not underflow before the exponential
        return scale * (first - second).exp()

    @override
    def log_prob(
        self, value: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        ratio = value / scale
        density = (
            torch.xlogy(alpha - 1.0, ratio)
            - torch.special.xlog1py(alpha + beta, ratio)
            - torch.lgamma(alpha)
            - torch.lgamma(beta)
            + torch.lgamma(alpha + beta)
            - scale.log()
        )
        return density.where(value >= 0, -torch.inf)
