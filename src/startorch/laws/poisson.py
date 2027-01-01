r"""Contain the Poisson law."""

from __future__ import annotations

__all__ = ["Poisson"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import RejectionLaw
from startorch.laws.samplers import poisson
from startorch.utils.domain import (
    POSITIVE,
    Domain,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys
    from startorch.core.var import Kind

    Parameter = Expr | str | float | torch.Tensor | list | dict


class Poisson(RejectionLaw):
    r"""Implement the Poisson law.

    Args:
        rate: The rate, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import Poisson
    >>> Poisson(rate=3.0).sample(3, rng=1).dtype
    torch.int64

    ```
    """

    kind: ClassVar[Kind] = "int"
    domains: ClassVar[dict[str, Domain]] = {"rate": POSITIVE}

    def __init__(
        self,
        rate: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, rate=rate)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        del shape  # the parameter has the shape of the values
        return poisson(parameters[0], keys)

    @override
    def log_prob(self, value: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
        law = torch.distributions.Poisson(rate, validate_args=False)
        return law.log_prob(value).where(value >= 0, -torch.inf)
