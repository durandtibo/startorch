r"""Contain the LogNormal law."""

from __future__ import annotations

__all__ = ["LogNormal"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import Law, Truncation
from startorch.utils.domain import POSITIVE, REAL, Domain
from startorch.utils.standard import NORMAL

if TYPE_CHECKING:
    from startorch.core.expr import Expr

    Parameter = Expr | str | float | torch.Tensor | list | dict


class LogNormal(Law):
    r"""Implement the log-Normal law, the exponential of a Normal law.

    Args:
        mean: The mean of the Normal law.
        std: The standard deviation of the Normal law, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import LogNormal
    >>> LogNormal().sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"mean": REAL, "std": POSITIVE}

    def __init__(
        self,
        mean: Parameter = 0.0,
        std: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, mean=mean, std=std)

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        return torch.randn(shape, generator=generator, device=device)

    @override
    def transform(self, noise: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return (mean + std * noise).exp()

    @override
    def log_prob(self, value: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        law = torch.distributions.LogNormal(mean, std, validate_args=False)
        return law.log_prob(value).where(value > 0, -torch.inf)

    @override
    def truncation(self, mean: torch.Tensor, std: torch.Tensor) -> Truncation:
        return Truncation(
            NORMAL,
            lambda x: (x.clamp(min=0).log() - mean) / std,
            lambda z: (mean + std * z).exp(),
        )
