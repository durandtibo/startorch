r"""Contain the law fitted to a table: a Gaussian copula with empirical
margins."""

from __future__ import annotations

__all__ = ["EmpiricalCopula", "fit"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_isinstance
from typing_extensions import override

from startorch.core.law import Law
from startorch.utils.domain import REAL, Domain
from startorch.utils.linalg import cholesky_ex, covariance_relations
from startorch.utils.validation import validate_all_finite, validate_ndim

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys
    from startorch.core.var import Var

    Parameter = Expr | str | float | torch.Tensor | list | dict

# the weight of the identity in a fitted correlation, so that it is positive definite
_SHRINKAGE = 1e-4


class EmpiricalCopula(Law):
    r"""Implement a Gaussian copula with empirical margins: each value is
    a row of variables whose margins are the ones of a table and whose
    dependence is the one of a multivariate Normal law.

    The values of a column are values of this column of the table, so
    discrete columns keep their categories. It has no density.

    Args:
        table: The values of each column, of shape ``(num_rows, d)``,
            each column sorted on its own.
        correlation: The correlation matrix of the copula, of shape
            ``(d, d)``.
        shape: The event shape, before the row. ``None`` means the shape
            of the parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not finite, a constant
            correlation is not symmetric and positive definite or the
            sizes of the parameters are not the same.

    Example usage:

    ```pycon

    >>> from startorch.laws import EmpiricalCopula
    >>> law = EmpiricalCopula([[0.0, 5.0], [1.0, 6.0]], [[1.0, 0.0], [0.0, 1.0]])
    >>> law.sample(4, rng=1).shape
    torch.Size([4, 2])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"table": REAL, "correlation": REAL}
    core_ndim: ClassVar[dict[str, int]] = {"table": 2, "correlation": 2}

    noise_kind = "normal"

    def __init__(
        self,
        table: Parameter,
        correlation: Parameter,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, table=table, correlation=correlation)

    @override
    def core_shape(self, variables: Mapping[str, Var]) -> tuple[int, ...]:
        num_rows, num_columns = variables["table"].shape[-2:]
        matrix = variables["correlation"].shape[-2:]
        if num_rows < 1:
            msg = "`table` has to have at least 1 row"
            raise ValueError(msg)
        if matrix != (num_columns, num_columns):
            msg = (
                f"`correlation` has to be of size ({num_columns}, {num_columns}), as `table` "
                f"has {num_columns} columns (received {matrix})"
            )
            raise ValueError(msg)
        return (num_columns,)

    @override
    def noise(self, shape: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        return keys.normal(shape)

    @override
    def transform(
        self, noise: torch.Tensor, table: torch.Tensor, correlation: torch.Tensor
    ) -> torch.Tensor:
        factor = cholesky_ex(correlation)[0].to(noise.dtype).to(noise.device)
        uniform = torch.special.ndtr((factor @ noise.unsqueeze(-1)).squeeze(-1))
        num_rows = table.shape[-2]
        # the inverse of the empirical distribution function of each column
        index = (uniform * num_rows).long().clamp(0, num_rows - 1)
        table = table.expand(*index.shape[:-1], *table.shape[-2:])
        return table.gather(-2, index.unsqueeze(-2)).squeeze(-2)

    @override
    def relations(
        self, table: torch.Tensor, correlation: torch.Tensor
    ) -> list[tuple[torch.Tensor, str]]:
        del table  # no condition
        return covariance_relations(correlation, "correlation")


def fit(table: torch.Tensor) -> EmpiricalCopula:
    r"""Fit a Gaussian copula with empirical margins to a table, to make
    data like real data.

    The correlation is the one of the normal scores of the ranks, which
    does not change if a column is transformed by an increasing function.
    The values of the fitted law are values of the columns of the table:
    do not use it to hide the values of a sensitive table.

    Args:
        table: The table, of shape ``(num_rows, num_columns)``, with at
            least 2 rows.

    Returns:
        The fitted law.

    Raises:
        TypeError: if ``table`` is not a tensor.
        ValueError: if ``table`` is not a matrix of finite values with
            at least 2 rows.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.laws import fit
    >>> table = torch.tensor([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    >>> fit(table).sample(5, rng=1).shape
    torch.Size([5, 2])

    ```
    """
    validate_isinstance(table, torch.Tensor, name="table")
    validate_ndim(table, 2, "table")
    validate_all_finite(table, "table")
    num_rows = table.shape[0]
    if num_rows < 2:
        msg = f"`table` has to have at least 2 rows (received {num_rows})"
        raise ValueError(msg)
    columns = table.detach().cpu().double().T.contiguous()
    ordered = columns.sort(dim=1).values.contiguous()
    # the mean rank of equal values
    ranks = torch.searchsorted(ordered, columns) + torch.searchsorted(ordered, columns, right=True)
    scores = torch.special.ndtri(ranks / (2.0 * num_rows))
    scores = scores - scores.mean(dim=1, keepdim=True)
    norms = scores.norm(dim=1, keepdim=True)
    # a constant column is independent of the others
    scores = scores / torch.where(norms > 0, norms, 1.0)
    correlation = (1.0 - _SHRINKAGE) * (scores @ scores.T)
    correlation.fill_diagonal_(1.0)
    return EmpiricalCopula(ordered.T.to(table.dtype), correlation.to(torch.get_default_dtype()))
