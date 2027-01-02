r"""Contain the geometric law."""

from __future__ import annotations

__all__ = ["Geometric"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import Law
from startorch.utils.domain import POSITIVE_PROBABILITY, Domain

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys
    from startorch.core.var import Kind

    Parameter = Expr | str | float | torch.Tensor | list | dict


class Geometric(Law):
    r"""Implement the geometric law: the number of failures before the
    first success.

    Args:
        prob: The probability of a success, in ``(0, 1]``.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not valid.

    Example usage:

    ```pycon

    >>> from startorch.laws import Geometric
    >>> Geometric(prob=1.0).sample(3, rng=1)
    tensor([0, 0, 0])

    ```
    """

    kind: ClassVar[Kind] = "int"
    domains: ClassVar[dict[str, Domain]] = {"prob": POSITIVE_PROBABILITY}

    noise_kind = "uniform"

    def __init__(
        self,
        prob: Parameter = 0.5,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, prob=prob)

    @override
    def noise(self, shape: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        return keys.uniform(shape)

    @override
    def transform(self, noise: torch.Tensor, prob: torch.Tensor) -> torch.Tensor:
        # the inverse of the distribution function
        return (torch.log1p(-noise) / torch.log1p(-prob)).floor().long()

    @override
    def log_prob(self, value: torch.Tensor, prob: torch.Tensor) -> torch.Tensor:
        count = value.to(prob.dtype)
        density = torch.special.xlog1py(count, -prob) + prob.log()
        return density.where((count >= 0) & (count == count.trunc()), -torch.inf)
