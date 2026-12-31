r"""Contain the Exponential law and the laws that are transformations of
it."""

from __future__ import annotations

__all__ = ["Exponential", "Laplace", "Pareto", "Weibull"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import Law, Truncation
from startorch.utils.domain import POSITIVE, REAL, Domain
from startorch.utils.standard import EXPONENTIAL, LAPLACE

if TYPE_CHECKING:
    from startorch.core.expr import Expr

    Parameter = Expr | str | float | torch.Tensor | list | dict


class Exponential(Law):
    r"""Implement the Exponential law.

    Args:
        rate: The rate, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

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

    def __init__(
        self,
        rate: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, rate=rate)

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        return torch.empty(shape, device=device).exponential_(generator=generator)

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


class Laplace(Law):
    r"""Implement the Laplace law.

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

    >>> from startorch.laws import Laplace
    >>> Laplace().sample(3, rng=1).shape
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
        # the difference of two standard exponential values follows the standard Laplace law
        first = torch.empty(shape, device=device).exponential_(generator=generator)
        second = torch.empty(shape, device=device).exponential_(generator=generator)
        return first - second

    @override
    def transform(
        self, noise: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        return loc + scale * noise

    @override
    def log_prob(self, value: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return torch.distributions.Laplace(loc, scale, validate_args=False).log_prob(value)

    @override
    def truncation(self, loc: torch.Tensor, scale: torch.Tensor) -> Truncation:
        return Truncation(
            LAPLACE,
            lambda x: (x - loc) / scale,
            lambda z: loc + scale * z,
        )


class Pareto(Law):
    r"""Implement the Pareto law.

    Args:
        concentration: The shape parameter, greater than 0.
        scale: The minimum value, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import Pareto
    >>> Pareto(concentration=3.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"concentration": POSITIVE, "scale": POSITIVE}

    def __init__(
        self,
        concentration: Parameter = 1.0,
        scale: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, concentration=concentration, scale=scale)

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        return torch.empty(shape, device=device).exponential_(generator=generator)

    @override
    def transform(
        self, noise: torch.Tensor, concentration: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        return scale * (noise / concentration).exp()

    @override
    def log_prob(
        self, value: torch.Tensor, concentration: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        law = torch.distributions.Pareto(scale, concentration, validate_args=False)
        return law.log_prob(value).where(value >= scale, -torch.inf)

    @override
    def truncation(self, concentration: torch.Tensor, scale: torch.Tensor) -> Truncation:
        return Truncation(
            EXPONENTIAL,
            lambda x: (x / scale).clamp(min=1).log() * concentration,
            lambda z: scale * (z / concentration).exp(),
        )


class Weibull(Law):
    r"""Implement the Weibull law.

    Args:
        concentration: The shape parameter, greater than 0.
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

    >>> from startorch.laws import Weibull
    >>> Weibull(concentration=2.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"concentration": POSITIVE, "scale": POSITIVE}

    def __init__(
        self,
        concentration: Parameter = 1.0,
        scale: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, concentration=concentration, scale=scale)

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        return torch.empty(shape, device=device).exponential_(generator=generator)

    @override
    def transform(
        self, noise: torch.Tensor, concentration: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        return scale * noise.pow(concentration.reciprocal())

    @override
    def log_prob(
        self, value: torch.Tensor, concentration: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        law = torch.distributions.Weibull(scale, concentration, validate_args=False)
        return law.log_prob(value).where(value >= 0, -torch.inf)

    @override
    def truncation(self, concentration: torch.Tensor, scale: torch.Tensor) -> Truncation:
        return Truncation(
            EXPONENTIAL,
            lambda x: (x.clamp(min=0) / scale).pow(concentration),
            lambda z: scale * z.pow(concentration.reciprocal()),
        )
