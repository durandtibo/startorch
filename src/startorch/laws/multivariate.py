r"""Contain the multivariate Normal law."""

from __future__ import annotations

__all__ = ["MultivariateNormal"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import Law
from startorch.utils.domain import REAL, Domain

if TYPE_CHECKING:
    from collections.abc import Mapping

    from startorch.core.expr import Expr
    from startorch.core.var import Var

    Parameter = Expr | str | float | torch.Tensor | list | dict


class MultivariateNormal(Law):
    r"""Implement the multivariate Normal law.

    Args:
        mean: The mean, along the last dimension of length ``d``.
        covariance: The covariance matrices, symmetric and positive
            definite, along the last two dimensions of length ``d``.
        shape: The event shape, before the vector. ``None`` means the
            shape of the parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not finite, a constant
            covariance is not symmetric and positive definite or the
            sizes of the parameters are not the same.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.laws import MultivariateNormal
    >>> MultivariateNormal(torch.zeros(3), torch.eye(3)).sample(4, rng=1).shape
    torch.Size([4, 3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"mean": REAL, "covariance": REAL}
    core_ndim: ClassVar[dict[str, int]] = {"mean": 1, "covariance": 2}

    def __init__(
        self,
        mean: Parameter,
        covariance: Parameter,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, mean=mean, covariance=covariance)

    @override
    def core_shape(self, variables: Mapping[str, Var]) -> tuple[int, ...]:
        size = variables["mean"].shape[-1]
        matrix = variables["covariance"].shape[-2:]
        if matrix != (size, size):
            msg = (
                f"`covariance` has to be of size ({size}, {size}), as `mean` has {size} "
                f"values (received {matrix})"
            )
            raise ValueError(msg)
        return (size,)

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        return torch.randn(shape, generator=generator, device=device)

    @override
    def transform(
        self, noise: torch.Tensor, mean: torch.Tensor, covariance: torch.Tensor
    ) -> torch.Tensor:
        factor = _factorize(covariance)[0].to(noise.dtype).to(noise.device)
        return mean + (factor @ noise.unsqueeze(-1)).squeeze(-1)

    @override
    def log_prob(
        self, value: torch.Tensor, mean: torch.Tensor, covariance: torch.Tensor
    ) -> torch.Tensor:
        law = torch.distributions.MultivariateNormal(mean, covariance, validate_args=False)
        return law.log_prob(value)

    @override
    def relations(
        self, mean: torch.Tensor, covariance: torch.Tensor
    ) -> list[tuple[torch.Tensor, str]]:
        symmetric = torch.isclose(covariance, covariance.mT).all()
        positive = (_factorize(covariance)[1] == 0).all()
        return [
            (symmetric, "`covariance` has to be symmetric"),
            (positive.to(covariance.device), "`covariance` has to be positive definite"),
        ]


def _factorize(covariance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Compute the Cholesky factors of covariance matrices.

    The factors are computed on the CPU in ``float64``, which every
    device and data type supports.

    Args:
        covariance: The matrices, of shape ``(..., d, d)``.

    Returns:
        The lower triangular factors and, for each matrix, an integer
            that is 0 if the matrix is positive definite.
    """
    matrix = covariance.cpu().double()
    # a matrix that is repeated for each example is factorized once
    if matrix.ndim > 2 and covariance.stride(0) == 0 and covariance.shape[0] > 1:
        factor, info = torch.linalg.cholesky_ex(matrix[:1])
        return factor.expand(matrix.shape), info.expand(matrix.shape[:-2])
    factor, info = torch.linalg.cholesky_ex(matrix)
    return factor, info
