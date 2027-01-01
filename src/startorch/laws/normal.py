r"""Contain the Normal law."""

from __future__ import annotations

__all__ = ["Normal"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import Law, Truncation
from startorch.utils.domain import POSITIVE, REAL, Domain
from startorch.utils.standard import NORMAL

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys

    Parameter = Expr | str | float | torch.Tensor | list | dict


class Normal(Law):
    r"""Implement the Normal law.

    Args:
        mean: The mean.
        std: The standard deviation, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import Normal
    >>> Normal(mean=1.0, shape=(3,)).sample(2, rng=1).shape
    torch.Size([2, 3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"mean": REAL, "std": POSITIVE}

    noise_kind = "normal"

    def __init__(
        self,
        mean: Parameter = 0.0,
        std: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, mean=mean, std=std)

    @override
    def noise(self, shape: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        return keys.normal(shape)

    @override
    def transform(self, noise: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return mean + std * noise

    @override
    def log_prob(self, value: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return torch.distributions.Normal(mean, std, validate_args=False).log_prob(value)

    @override
    def truncation(self, mean: torch.Tensor, std: torch.Tensor) -> Truncation:
        return Truncation(
            NORMAL,
            lambda x: (x - mean) / std,
            lambda z: mean + std * z,
        )
