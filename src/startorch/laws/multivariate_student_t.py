r"""Contain the multivariate Student's t law."""

from __future__ import annotations

__all__ = ["MultivariateStudentT"]

import math
from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import RejectionLaw
from startorch.laws.samplers import log_standard_gamma
from startorch.utils.domain import POSITIVE, REAL, Domain
from startorch.utils.linalg import cholesky_ex, covariance_relations

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys
    from startorch.core.var import Var

    Parameter = Expr | str | float | torch.Tensor | list | dict


class MultivariateStudentT(RejectionLaw):
    r"""Implement the multivariate Student's t law.

    Args:
        df: The number of degrees of freedom, greater than 0.
        loc: The location, along the last dimension of length ``d``.
        scale_matrix: The scale matrices, symmetric and positive
            definite, along the last two dimensions of length ``d``.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not valid.

    Example usage:

    ```pycon

    >>> from startorch.laws import MultivariateStudentT
    >>> MultivariateStudentT(3.0, [0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]]).sample(4, rng=1).shape
    torch.Size([4, 2])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"df": POSITIVE, "loc": REAL, "scale_matrix": REAL}
    core_ndim: ClassVar[dict[str, int]] = {"loc": 1, "scale_matrix": 2}

    def __init__(
        self,
        df: Parameter,
        loc: Parameter,
        scale_matrix: Parameter,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, df=df, loc=loc, scale_matrix=scale_matrix)

    @override
    def core_shape(self, variables: Mapping[str, Var]) -> tuple[int, ...]:
        size = variables["loc"].shape[-1]
        matrix = variables["scale_matrix"].shape[-2:]
        if matrix != (size, size):
            msg = (
                f"`scale_matrix` has to be of size ({size}, {size}), as `loc` has {size} "
                f"values (received {matrix})"
            )
            raise ValueError(msg)
        return (size,)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        df, loc, scale_matrix = parameters
        factor = cholesky_ex(scale_matrix)[0].to(loc)
        normal = keys.fork("normal").normal(shape).to(loc.dtype)
        chi2 = 2.0 * log_standard_gamma(df / 2.0, keys.fork("chi2")).exp()
        deviation = (factor @ normal.unsqueeze(-1)).squeeze(-1)
        return loc + deviation * (df / chi2).sqrt().unsqueeze(-1)

    @override
    def log_prob(
        self,
        value: torch.Tensor,
        df: torch.Tensor,
        loc: torch.Tensor,
        scale_matrix: torch.Tensor,
    ) -> torch.Tensor:
        size = loc.shape[-1]
        factor = cholesky_ex(scale_matrix)[0].to(loc)
        deviation = (value - loc).unsqueeze(-1)
        solved = torch.linalg.solve_triangular(
            factor.expand(*deviation.shape[:-2], size, size), deviation, upper=False
        )
        distance = solved.squeeze(-1).square().sum(dim=-1)
        return (
            torch.lgamma((df + size) / 2.0)
            - torch.lgamma(df / 2.0)
            - 0.5 * size * (df.log() + math.log(math.pi))
            - factor.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1)
            - 0.5 * (df + size) * torch.log1p(distance / df)
        )

    @override
    def relations(
        self, df: torch.Tensor, loc: torch.Tensor, scale_matrix: torch.Tensor
    ) -> list[tuple[torch.Tensor, str]]:
        del df, loc  # no condition
        return covariance_relations(scale_matrix, "scale_matrix")
