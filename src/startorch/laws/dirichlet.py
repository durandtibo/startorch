r"""Contain the Dirichlet law."""

from __future__ import annotations

__all__ = ["Dirichlet"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import RejectionLaw
from startorch.laws.samplers import log_standard_gamma
from startorch.utils.domain import POSITIVE, Domain

if TYPE_CHECKING:
    from collections.abc import Mapping

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys
    from startorch.core.var import Var

    Parameter = Expr | str | float | torch.Tensor | list | dict


class Dirichlet(RejectionLaw):
    r"""Implement the Dirichlet law: each value is a vector of probabilities.

    Args:
        concentration: The concentration of each category, greater than
            0, along the last dimension.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import Dirichlet
    >>> Dirichlet([1.0, 1.0, 1.0]).sample(2, rng=1).shape
    torch.Size([2, 3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"concentration": POSITIVE}
    core_ndim: ClassVar[dict[str, int]] = {"concentration": 1}

    def __init__(
        self,
        concentration: Parameter,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, concentration=concentration)

    @override
    def core_shape(self, variables: Mapping[str, Var]) -> tuple[int, ...]:
        return variables["concentration"].shape[-1:]

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        del shape  # the parameter has the shape of the values
        return torch.softmax(log_standard_gamma(parameters[0], keys), dim=-1)

    @override
    def log_prob(self, value: torch.Tensor, concentration: torch.Tensor) -> torch.Tensor:
        density = torch.distributions.Dirichlet(concentration, validate_args=False).log_prob(value)
        # the sum of a sample is 1 up to the rounding errors
        tolerance = torch.finfo(value.dtype).eps ** 0.5
        inside = (value >= 0).all(dim=-1) & ((value.sum(dim=-1) - 1).abs() <= tolerance)
        return density.where(inside, -torch.inf)
