r"""Contain the Cauchy laws."""

from __future__ import annotations

__all__ = ["Cauchy", "HalfCauchy"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import Law, Truncation
from startorch.utils.domain import POSITIVE, REAL, Domain
from startorch.utils.standard import CAUCHY, HALF_CAUCHY

if TYPE_CHECKING:
    from startorch.core.expr import Expr

    Parameter = Expr | str | float | torch.Tensor | list | dict


class Cauchy(Law):
    r"""Implement the Cauchy law.

    Args:
        loc: The location.
        scale: The scale, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import Cauchy
    >>> Cauchy().sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"loc": REAL, "scale": POSITIVE}

    def __init__(
        self,
        loc: Parameter = 0.0,
        scale: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, loc=loc, scale=scale)

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        return torch.empty(shape, device=device).cauchy_(generator=generator)

    @override
    def transform(
        self, noise: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        return loc + scale * noise

    @override
    def log_prob(self, value: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return torch.distributions.Cauchy(loc, scale, validate_args=False).log_prob(value)

    @override
    def truncation(self, loc: torch.Tensor, scale: torch.Tensor) -> Truncation:
        return Truncation(
            CAUCHY,
            lambda x: (x - loc) / scale,
            lambda z: loc + scale * z,
        )


class HalfCauchy(Law):
    r"""Implement the half-Cauchy law, the absolute value of a centered Cauchy law.

    Args:
        scale: The scale, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import HalfCauchy
    >>> HalfCauchy().sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"scale": POSITIVE}

    def __init__(
        self,
        scale: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, scale=scale)

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        return torch.empty(shape, device=device).cauchy_(generator=generator)

    @override
    def transform(self, noise: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return scale * noise.abs()

    @override
    def log_prob(self, value: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return (
            torch.distributions.HalfCauchy(scale, validate_args=False)
            .log_prob(value)
            .where(value >= 0, -torch.inf)
        )

    @override
    def truncation(self, scale: torch.Tensor) -> Truncation:
        return Truncation(
            HALF_CAUCHY,
            lambda x: x / scale,
            lambda z: scale * z,
        )
