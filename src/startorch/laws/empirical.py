r"""Contain the empirical law of a table."""

from __future__ import annotations

__all__ = ["Empirical"]

from typing import TYPE_CHECKING, ClassVar

from typing_extensions import override

from startorch.core.law import Law
from startorch.utils.domain import REAL, Domain

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import torch

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys
    from startorch.core.var import Var

    Parameter = Expr | str | torch.Tensor | list | dict


class Empirical(Law):
    r"""Implement the law that draws the rows of a table with
    replacement, as in a bootstrap.

    The values have one more dimension, the columns of the table.

    Args:
        table: The table, of shape ``(num_rows, num_columns)``.
        shape: The event shape. ``None`` means the shape of ``table``
            without its last two dimensions.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if ``table`` does not give an expression.
        ValueError: if ``table`` has less than 2 dimensions or no row, or
            a constant table is not finite.

    Example usage:

    ```pycon

    >>> from startorch.laws import Empirical
    >>> Empirical([[1.0, 2.0], [3.0, 4.0]]).sample(3, rng=1).shape
    torch.Size([3, 2])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"table": REAL}
    core_ndim: ClassVar[dict[str, int]] = {"table": 2}

    def __init__(
        self,
        table: Parameter,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, table=table)

    @override
    def core_shape(self, variables: Mapping[str, Var]) -> tuple[int, ...]:
        num_rows, num_columns = variables["table"].shape[-2:]
        if num_rows < 1:
            msg = "`table` has to have at least 1 row"
            raise ValueError(msg)
        return (num_columns,)

    @override
    def noise(self, shape: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        # one value per row, not per column
        return keys.uniform(shape[:-1])

    @override
    def transform(self, noise: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        num_rows = table.shape[-2]
        index = (noise * num_rows).long().clamp_max(num_rows - 1)
        index = index[..., None, None].expand(*index.shape, 1, table.shape[-1])
        return table.gather(-2, index).squeeze(-2)

    @override
    def log_prob(self, value: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        # the proportion of the rows that are the value
        return (table == value.unsqueeze(-2)).all(dim=-1).to(table.dtype).mean(dim=-1).log()
