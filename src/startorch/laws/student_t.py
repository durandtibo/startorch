r"""Contain the StudentT law."""

from __future__ import annotations

__all__ = ["StudentT"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import RejectionLaw
from startorch.laws.samplers import log_standard_gamma
from startorch.utils.domain import POSITIVE, REAL, Domain

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys

    Parameter = Expr | str | float | torch.Tensor | list | dict


class StudentT(RejectionLaw):
    r"""Implement the Student's t law.

    Args:
        df: The number of degrees of freedom, greater than 0.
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

    >>> from startorch.laws import StudentT
    >>> StudentT(df=3.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"df": POSITIVE, "loc": REAL, "scale": POSITIVE}

    def __init__(
        self,
        df: Parameter,
        loc: Parameter = 0.0,
        scale: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, df=df, loc=loc, scale=scale)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        df, loc, scale = parameters
        normal = keys.normal(shape)
        chi2 = 2.0 * log_standard_gamma(df / 2.0, keys).exp()
        return loc + scale * normal * (df / chi2).sqrt()

    @override
    def log_prob(
        self, value: torch.Tensor, df: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        law = torch.distributions.StudentT(df, loc, scale, validate_args=False)
        return law.log_prob(value)
