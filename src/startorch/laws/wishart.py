r"""Contain the Wishart and inverse Wishart laws."""

from __future__ import annotations

__all__ = ["InverseWishart", "Wishart"]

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


class Wishart(RejectionLaw):
    r"""Implement the Wishart law of the symmetric positive definite
    matrices. The mean is ``df * scale_matrix``.

    Args:
        df: The number of degrees of freedom, greater than ``d - 1``.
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

    >>> from startorch.laws import Wishart
    >>> Wishart(3.0, [[1.0, 0.0], [0.0, 1.0]]).sample(4, rng=1).shape
    torch.Size([4, 2, 2])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"df": POSITIVE, "scale_matrix": REAL}
    core_ndim: ClassVar[dict[str, int]] = {"scale_matrix": 2}

    def __init__(
        self,
        df: Parameter,
        scale_matrix: Parameter,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, df=df, scale_matrix=scale_matrix)

    @override
    def core_shape(self, variables: Mapping[str, Var]) -> tuple[int, ...]:
        matrix = variables["scale_matrix"].shape[-2:]
        if matrix[0] != matrix[1]:
            msg = f"`scale_matrix` has to be square (received {matrix})"
            raise ValueError(msg)
        return tuple(matrix)

    @override
    def relations(
        self, df: torch.Tensor, scale_matrix: torch.Tensor
    ) -> list[tuple[torch.Tensor, str]]:
        size = scale_matrix.shape[-1]
        return [
            ((df > size - 1).all(), f"`df` has to be greater than {size - 1}"),
            *covariance_relations(scale_matrix, "scale_matrix"),
        ]

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        df, scale_matrix = parameters
        factor = cholesky_ex(scale_matrix)[0].to(scale_matrix)
        product = factor @ _bartlett(shape, df, keys)
        return _symmetrize(product @ product.mT)

    @override
    def log_prob(
        self, value: torch.Tensor, df: torch.Tensor, scale_matrix: torch.Tensor
    ) -> torch.Tensor:
        size = value.shape[-1]
        inside, factor = _factorize(value)
        scale_factor = cholesky_ex(scale_matrix)[0].to(value)
        # the trace of inverse(scale_matrix) @ value
        solved = torch.linalg.solve_triangular(
            scale_factor.expand(factor.shape), factor, upper=False
        )
        density = (
            (df - size - 1) * _half_log_det(factor)
            - 0.5 * solved.square().sum(dim=(-2, -1))
            - 0.5 * df * size * math.log(2.0)
            - df * _half_log_det(scale_factor)
            - torch.mvlgamma(df / 2.0, size)
        )
        return density.where(inside, -torch.inf)


class InverseWishart(RejectionLaw):
    r"""Implement the inverse Wishart law: the inverse of the values
    follows a Wishart law of scale the inverse of ``scale_matrix``.

    Args:
        df: The number of degrees of freedom, greater than ``d - 1``.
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

    >>> from startorch.laws import InverseWishart
    >>> InverseWishart(3.0, [[1.0, 0.0], [0.0, 1.0]]).sample(4, rng=1).shape
    torch.Size([4, 2, 2])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"df": POSITIVE, "scale_matrix": REAL}
    core_ndim: ClassVar[dict[str, int]] = {"scale_matrix": 2}

    def __init__(
        self,
        df: Parameter,
        scale_matrix: Parameter,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, df=df, scale_matrix=scale_matrix)

    @override
    def core_shape(self, variables: Mapping[str, Var]) -> tuple[int, ...]:
        matrix = variables["scale_matrix"].shape[-2:]
        if matrix[0] != matrix[1]:
            msg = f"`scale_matrix` has to be square (received {matrix})"
            raise ValueError(msg)
        return tuple(matrix)

    @override
    def relations(
        self, df: torch.Tensor, scale_matrix: torch.Tensor
    ) -> list[tuple[torch.Tensor, str]]:
        size = scale_matrix.shape[-1]
        return [
            ((df > size - 1).all(), f"`df` has to be greater than {size - 1}"),
            *covariance_relations(scale_matrix, "scale_matrix"),
        ]

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        df, scale_matrix = parameters
        factor = cholesky_ex(scale_matrix)[0].to(scale_matrix)
        bartlett = _bartlett(shape, df, keys)
        # factor @ inverse(bartlett).T, without forming an inverse
        product = torch.linalg.solve_triangular(
            bartlett.mT, factor.expand(bartlett.shape), upper=True, left=False
        )
        return _symmetrize(product @ product.mT)

    @override
    def log_prob(
        self, value: torch.Tensor, df: torch.Tensor, scale_matrix: torch.Tensor
    ) -> torch.Tensor:
        size = value.shape[-1]
        inside, factor = _factorize(value)
        scale_factor = cholesky_ex(scale_matrix)[0].to(value)
        # the trace of scale_matrix @ inverse(value)
        solved = torch.linalg.solve_triangular(
            factor, scale_factor.expand(factor.shape), upper=False
        )
        density = (
            df * _half_log_det(scale_factor)
            - 0.5 * df * size * math.log(2.0)
            - torch.mvlgamma(df / 2.0, size)
            - (df + size + 1) * _half_log_det(factor)
            - 0.5 * solved.square().sum(dim=(-2, -1))
        )
        return density.where(inside, -torch.inf)


def _bartlett(shape: tuple[int, ...], df: torch.Tensor, keys: Keys) -> torch.Tensor:
    r"""Draw the lower triangular factors of the Bartlett decomposition
    of Wishart matrices of identity scale.

    Args:
        shape: The shape of the factors, ``(..., d, d)``.
        df: The degrees of freedom, of shape ``shape[:-2]``, greater
            than ``d - 1``.
        keys: The noise.

    Returns:
        The factors.
    """
    size = shape[-1]
    offsets = torch.arange(size, dtype=df.dtype, device=df.device)
    half = (0.5 * (df.unsqueeze(-1) - offsets)).contiguous()
    # the square roots of chi-square values
    diagonal = (0.5 * (log_standard_gamma(half, keys.fork("diagonal")) + math.log(2.0))).exp()
    normal = keys.fork("normal").normal(shape).to(df.dtype)
    return normal.tril(-1) + torch.diag_embed(diagonal)


def _symmetrize(matrices: torch.Tensor) -> torch.Tensor:
    r"""Remove the rounding errors that make matrices not symmetric.

    Args:
        matrices: The matrices, of shape ``(..., d, d)``.

    Returns:
        The symmetric parts of the matrices.
    """
    return 0.5 * (matrices + matrices.mT)


def _factorize(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Compute the Cholesky factors of the values of a law of positive
    definite matrices.

    Args:
        value: The matrices, of shape ``(..., d, d)``.

    Returns:
        For each matrix, ``True`` if it is symmetric and positive
            definite, and its lower triangular factor, the identity
            otherwise.
    """
    symmetric = torch.isclose(value, value.mT).flatten(-2).all(dim=-1)
    factor, info = torch.linalg.cholesky_ex(value)
    inside = symmetric & (info == 0)
    identity = torch.eye(value.shape[-1], dtype=factor.dtype, device=factor.device)
    return inside, torch.where(inside[..., None, None], factor, identity)


def _half_log_det(factor: torch.Tensor) -> torch.Tensor:
    r"""Compute half the log determinant of matrices from their Cholesky
    factors.

    Args:
        factor: The factors, of shape ``(..., d, d)``.

    Returns:
        The values, of shape ``(...)``.
    """
    return factor.diagonal(dim1=-2, dim2=-1).log().sum(dim=-1)
