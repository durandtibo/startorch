r"""Contain the LKJ law of the correlation matrices."""

from __future__ import annotations

__all__ = ["LKJCorrelation"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_ge, validate_int
from typing_extensions import override

from startorch.core.law import RejectionLaw
from startorch.laws.samplers import log_standard_gamma
from startorch.utils.domain import POSITIVE, Domain

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys
    from startorch.core.var import Var

    Parameter = Expr | str | float | torch.Tensor | list | dict


class LKJCorrelation(RejectionLaw):
    r"""Implement the law of Lewandowski, Kurowicka and Joe of the
    correlation matrices.

    The density of a matrix is proportional to its determinant to the
    power ``concentration - 1``. The values have two more dimensions,
    ``(size, size)``.

    Args:
        size: The number of rows of the matrices, at least 2.
        concentration: The concentration, greater than 0. 1 gives the
            uniform law, larger values matrices closer to the identity.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if ``size`` is not an integer or a parameter does not
            give an expression.
        ValueError: if ``size`` is lower than 2 or a constant parameter
            is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import LKJCorrelation
    >>> LKJCorrelation(3).sample(2, rng=1).shape
    torch.Size([2, 3, 3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"concentration": POSITIVE}

    def __init__(
        self,
        size: int,
        concentration: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        validate_int(size, name="size")
        validate_ge(size, 2, name="size")
        self._size = int(size)
        super().__init__(shape=shape, axes=axes, concentration=concentration)

    @override
    def core_shape(self, variables: Mapping[str, Var]) -> tuple[int, ...]:
        del variables  # the size is not a parameter
        return (self._size, self._size)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        (concentration,) = parameters
        size = self._size
        rows, columns = torch.tril_indices(size, size, offset=-1, device=keys.device)
        # the partial correlations are 2 * Beta(b, b) - 1, with b lower for each column
        b = concentration.unsqueeze(-1) + 0.5 * (size - 2 - columns).to(concentration.dtype)
        b = b.contiguous()
        first = log_standard_gamma(b, keys.fork("first"))
        second = log_standard_gamma(b, keys.fork("second"))
        partial = torch.zeros(*shape, dtype=concentration.dtype, device=concentration.device)
        partial[..., rows, columns] = torch.tanh(0.5 * (first - second)).to(concentration.dtype)
        # the Cholesky factor: each row has a norm of 1
        left = (1.0 - partial.square()).cumprod(dim=-1).sqrt()
        previous = torch.cat([torch.ones_like(left[..., :1]), left[..., :-1]], dim=-1)
        factor = (partial * previous).tril(-1) + torch.diag_embed(
            previous.diagonal(dim1=-2, dim2=-1)
        )
        matrix = factor @ factor.mT
        # exact symmetry and ones on the diagonal
        matrix = 0.5 * (matrix + matrix.mT)
        eye = torch.eye(size, dtype=torch.bool, device=matrix.device)
        return matrix.masked_fill(eye, 1.0)

    @override
    def log_prob(self, value: torch.Tensor, concentration: torch.Tensor) -> torch.Tensor:
        diagonal = value.diagonal(dim1=-2, dim2=-1)
        symmetric = torch.isclose(value, value.mT).flatten(-2).all(dim=-1)
        factor, info = torch.linalg.cholesky_ex(value)
        inside = symmetric & (info == 0) & torch.isclose(diagonal, diagonal.new_ones(())).all(-1)
        identity = torch.eye(self._size, dtype=factor.dtype, device=factor.device)
        factor = torch.where(inside[..., None, None], factor, identity)
        law = torch.distributions.LKJCholesky(self._size, concentration, validate_args=False)
        # the law of torch is the one of the Cholesky factor, whose Jacobian is removed
        powers = torch.arange(self._size - 1, -1, -1, dtype=factor.dtype, device=factor.device)
        jacobian = (powers * factor.diagonal(dim1=-2, dim2=-1).log()).sum(dim=-1)
        return (law.log_prob(factor) - jacobian).where(inside, -torch.inf)
