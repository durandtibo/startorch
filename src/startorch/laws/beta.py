r"""Contain the Beta law."""

from __future__ import annotations

__all__ = ["Beta"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import RejectionLaw
from startorch.utils.domain import POSITIVE, Domain

if TYPE_CHECKING:
    from startorch.core.expr import Expr

    Parameter = Expr | str | float | torch.Tensor | list | dict


class Beta(RejectionLaw):
    r"""Implement the Beta law.

    Args:
        alpha: The first shape parameter, greater than 0.
        beta: The second shape parameter, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import Beta
    >>> Beta(alpha=2.0, beta=3.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"alpha": POSITIVE, "beta": POSITIVE}

    def __init__(
        self,
        alpha: Parameter = 1.0,
        beta: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, alpha=alpha, beta=beta)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        generator: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        concentration = torch.stack(parameters, dim=-1)
        return torch._sample_dirichlet(concentration, generator=generator)[..., 0]

    @override
    def log_prob(
        self, value: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor
    ) -> torch.Tensor:
        law = torch.distributions.Beta(alpha, beta, validate_args=False)
        return law.log_prob(value).where((value >= 0) & (value <= 1), -torch.inf)
