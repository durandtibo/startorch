r"""Contain the Exponential law."""

from __future__ import annotations

__all__ = ["Exponential"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import Law, Truncation
from startorch.utils.domain import POSITIVE, Domain
from startorch.utils.standard import EXPONENTIAL

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys

    Parameter = Expr | str | float | torch.Tensor | list | dict


class Exponential(Law):
    r"""Implement the Exponential law.

    Args:
        rate: The rate, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import Exponential
    >>> Exponential(rate=2.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"rate": POSITIVE}

    noise_kind = "uniform"

    def __init__(
        self,
        rate: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, rate=rate)

    @override
    def noise(self, shape: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        # the inverse of the distribution function
        return torch.log1p(-keys.uniform(shape)).neg()

    @override
    def transform(self, noise: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
        return noise / rate

    @override
    def log_prob(self, value: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
        law = torch.distributions.Exponential(rate, validate_args=False)
        return law.log_prob(value).where(value >= 0, -torch.inf)

    @override
    def truncation(self, rate: torch.Tensor) -> Truncation:
        return Truncation(
            EXPONENTIAL,
            lambda x: x * rate,
            lambda z: z / rate,
        )
