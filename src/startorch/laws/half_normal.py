r"""Contain the HalfNormal law."""

from __future__ import annotations

__all__ = ["HalfNormal"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import Law, Truncation
from startorch.utils.domain import POSITIVE, Domain
from startorch.utils.standard import HALF_NORMAL

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys

    Parameter = Expr | str | float | torch.Tensor | list | dict


class HalfNormal(Law):
    r"""Implement the half-Normal law, the absolute value of a centered
    Normal law.

    Args:
        std: The standard deviation of the Normal law, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import HalfNormal
    >>> HalfNormal(std=2.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"std": POSITIVE}

    noise_kind = "normal"

    def __init__(
        self,
        std: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, std=std)

    @override
    def noise(self, shape: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        return keys.normal(shape)

    @override
    def transform(self, noise: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return std * noise.abs()

    @override
    def log_prob(self, value: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return (
            torch.distributions.HalfNormal(std, validate_args=False)
            .log_prob(value)
            .where(value >= 0, -torch.inf)
        )

    @override
    def truncation(self, std: torch.Tensor) -> Truncation:
        return Truncation(
            HALF_NORMAL,
            lambda x: x / std,
            lambda z: std * z,
        )
