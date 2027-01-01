r"""Contain the Gamma law."""

from __future__ import annotations

__all__ = ["Gamma"]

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


class Gamma(RejectionLaw):
    r"""Implement the Gamma law.

    Args:
        concentration: The shape parameter, greater than 0.
        rate: The rate, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import Gamma
    >>> Gamma(concentration=2.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"concentration": POSITIVE, "rate": POSITIVE}

    def __init__(
        self,
        concentration: Parameter = 1.0,
        rate: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, concentration=concentration, rate=rate)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        del shape  # the parameters have the shape of the values
        concentration, rate = parameters
        value = log_standard_gamma(concentration, keys).exp()
        # the smallest positive value, as a value of the law is not 0
        return value.clamp(min=torch.finfo(value.dtype).tiny) / rate

    @override
    def log_prob(
        self, value: torch.Tensor, concentration: torch.Tensor, rate: torch.Tensor
    ) -> torch.Tensor:
        law = torch.distributions.Gamma(concentration, rate, validate_args=False)
        return law.log_prob(value).where(value >= 0, -torch.inf)
