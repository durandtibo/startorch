r"""Contain the Gaussian copula."""

from __future__ import annotations

__all__ = ["GaussianCopula"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import Law
from startorch.utils.domain import REAL, Domain
from startorch.utils.linalg import cholesky_ex

if TYPE_CHECKING:
    from collections.abc import Mapping

    from startorch.core.expr import Expr
    from startorch.core.var import Var

    Parameter = Expr | str | float | torch.Tensor | list | dict


class GaussianCopula(Law):
    r"""Implement the Gaussian copula: each value is a vector of
    dependent variables that are each uniform in ``[0, 1]``.

    The dependence is the one of a multivariate Normal law of the given
    correlation. To give the variables other marginal laws, apply the
    inverse of their cumulative distribution functions, for example
    ``-Log()(1 - u)`` for an Exponential law.

    Args:
        correlation: The correlation matrices, symmetric, positive
            definite and with a diagonal of ones, along the last two
            dimensions of length ``d``.
        shape: The event shape, before the vector. ``None`` means the
            shape of the parameter.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if ``correlation`` does not give an expression.
        ValueError: if ``correlation`` is not a matrix, or a constant
            one is not a correlation matrix.

    Example usage:

    ```pycon

    >>> from startorch.laws import GaussianCopula
    >>> GaussianCopula([[1.0, 0.8], [0.8, 1.0]]).sample(4, rng=1).shape
    torch.Size([4, 2])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"correlation": REAL}
    core_ndim: ClassVar[dict[str, int]] = {"correlation": 2}

    def __init__(
        self,
        correlation: Parameter,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, correlation=correlation)

    @override
    def core_shape(self, variables: Mapping[str, Var]) -> tuple[int, ...]:
        matrix = variables["correlation"].shape[-2:]
        if matrix[0] != matrix[1]:
            msg = f"`correlation` has to be a square matrix (received {matrix})"
            raise ValueError(msg)
        return matrix[-1:]

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        return torch.randn(shape, generator=generator, device=device)

    @override
    def transform(self, noise: torch.Tensor, correlation: torch.Tensor) -> torch.Tensor:
        factor = cholesky_ex(correlation)[0].to(noise.dtype).to(noise.device)
        return torch.special.ndtr((factor @ noise.unsqueeze(-1)).squeeze(-1))

    @override
    def log_prob(self, value: torch.Tensor, correlation: torch.Tensor) -> torch.Tensor:
        factor = cholesky_ex(correlation)[0]
        inside = (value >= 0) & (value <= 1)
        normal = torch.special.ndtri(value.cpu().double().clamp(0.0, 1.0))
        # the density of the correlated values over the one of independent values
        white = torch.linalg.solve_triangular(factor, normal.unsqueeze(-1), upper=False).squeeze(-1)
        density = -factor.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1) - 0.5 * (
            white.square() - normal.square()
        ).sum(dim=-1)
        return density.to(value.dtype).to(value.device).where(inside.all(dim=-1), -torch.inf)

    @override
    def relations(self, correlation: torch.Tensor) -> list[tuple[torch.Tensor, str]]:
        if correlation.shape[-1] != correlation.shape[-2]:
            return [(torch.tensor(False), "`correlation` has to be a square matrix")]
        diagonal = correlation.diagonal(dim1=-2, dim2=-1)
        return [
            (torch.isclose(correlation, correlation.mT).all(), "`correlation` has to be symmetric"),
            (
                torch.isclose(diagonal, torch.ones_like(diagonal)).all(),
                "`correlation` has to have a diagonal of ones",
            ),
            (
                (cholesky_ex(correlation)[1] == 0).all().to(correlation.device),
                "`correlation` has to be positive definite",
            ),
        ]
