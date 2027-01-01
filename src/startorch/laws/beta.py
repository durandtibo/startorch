r"""Contain the Beta law."""

from __future__ import annotations

__all__ = ["Beta"]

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


class Beta(RejectionLaw):
    r"""Implement the Beta law.

    Args:
        alpha: The first shape parameter, greater than 0.
        beta: The second shape parameter, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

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
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, alpha=alpha, beta=beta)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        del shape  # the parameters have the shape of the values
        first, second = (
            log_standard_gamma(value, keys.fork(name))
            for name, value in zip(("first", "second"), parameters, strict=True)
        )
        # the ratio of the gamma values, which does not underflow
        return torch.sigmoid(first - second)

    @override
    def log_prob(
        self, value: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor
    ) -> torch.Tensor:
        law = torch.distributions.Beta(alpha, beta, validate_args=False)
        return law.log_prob(value).where((value >= 0) & (value <= 1), -torch.inf)
