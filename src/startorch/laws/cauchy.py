r"""Contain the Cauchy law."""

from __future__ import annotations

__all__ = ["Cauchy"]

import math
from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import Law, Truncation
from startorch.utils.domain import POSITIVE, REAL, Domain
from startorch.utils.standard import CAUCHY

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys

    Parameter = Expr | str | float | torch.Tensor | list | dict


class Cauchy(Law):
    r"""Implement the Cauchy law.

    Args:
        loc: The location.
        scale: The scale, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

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

    noise_kind = "uniform"

    def __init__(
        self,
        loc: Parameter = 0.0,
        scale: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, loc=loc, scale=scale)

    @override
    def noise(self, shape: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        # the inverse of the distribution function
        return torch.tan((keys.uniform(shape) - 0.5) * math.pi)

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
