r"""Contain the Normal law."""

from __future__ import annotations

__all__ = ["Normal"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import Law
from startorch.utils.domain import POSITIVE, REAL, Domain

if TYPE_CHECKING:
    from startorch.core.expr import Expr


class Normal(Law):
    r"""Implement the Normal law.

    Args:
        mean: The mean.
        std: The standard deviation, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant ``mean`` or ``std`` is not finite or
            ``std`` is not greater than 0.

    Example usage:

    ```pycon

    >>> from startorch.laws import Normal
    >>> Normal(mean=1.0, shape=(3,)).sample(2, rng=1).shape
    torch.Size([2, 3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"mean": REAL, "std": POSITIVE}

    def __init__(
        self,
        mean: Expr | str | float | torch.Tensor | dict = 0.0,
        std: Expr | str | float | torch.Tensor | dict = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__(shape=shape, mean=mean, std=std)

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        return torch.randn(shape, generator=generator, device=device)

    @override
    def transform(self, noise: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return mean + std * noise

    @override
    def log_prob(self, value: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return torch.distributions.Normal(mean, std, validate_args=False).log_prob(value)
