r"""Contain the uniform laws."""

from __future__ import annotations

__all__ = ["AsinhUniform", "Integer", "LogUniform", "Uniform"]

import math
from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import Law
from startorch.utils.domain import INTEGER, POSITIVE, REAL, Domain

if TYPE_CHECKING:
    from startorch.core.expr import Expr
    from startorch.core.var import Kind


class Uniform(Law):
    r"""Implement the uniform law on ``[low, high)``.

    Args:
        low: The lower bound.
        high: The upper bound, at least ``low``.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant bound is not finite, ``low`` is higher
            than ``high`` or ``high - low`` is not finite.

    Example usage:

    ```pycon

    >>> from startorch.laws import Uniform
    >>> Uniform(2.0, 3.0).sample(4, rng=1).shape
    torch.Size([4])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"low": REAL, "high": REAL}

    def __init__(
        self,
        low: Expr | str | float | torch.Tensor | dict = 0.0,
        high: Expr | str | float | torch.Tensor | dict = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, low=low, high=high)

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        return torch.rand(shape, generator=generator, device=device)

    @override
    def transform(self, noise: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        return low + noise * (high - low)

    @override
    def log_prob(self, value: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        inside = (value >= low) & (value <= high)
        return torch.where(inside, -torch.log(high - low), -math.inf)

    @override
    def relations(self, low: torch.Tensor, high: torch.Tensor) -> list[tuple[torch.Tensor, str]]:
        return [
            ((low <= high).all(), "`low` has to be lower or equal to `high`"),
            (torch.isfinite(high - low).all(), "`high - low` has to be finite"),
        ]


class LogUniform(Law):
    r"""Implement the law whose logarithm is uniform, on ``[low, high]``.

    Args:
        low: The lower bound, greater than 0.
        high: The upper bound, at least ``low``.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant bound is not valid.

    Example usage:

    ```pycon

    >>> from startorch.laws import LogUniform
    >>> LogUniform(0.1, 10.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"low": POSITIVE, "high": REAL}

    def __init__(
        self,
        low: Expr | str | float | torch.Tensor | list | dict,
        high: Expr | str | float | torch.Tensor | list | dict,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, low=low, high=high)

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        return torch.rand(shape, generator=generator, device=device)

    @override
    def transform(self, noise: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        log_low = low.log()
        values = (noise * (high.log() - log_low) + log_low).exp()
        return values.clamp(low, high)

    @override
    def log_prob(self, value: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        inside = (value >= low) & (value <= high)
        density = -value.log() - (high.log() - low.log()).log()
        return torch.where(inside, density, -math.inf)

    @override
    def relations(self, low: torch.Tensor, high: torch.Tensor) -> list[tuple[torch.Tensor, str]]:
        return [((low <= high).all(), "`low` has to be lower or equal to `high`")]


class AsinhUniform(Law):
    r"""Implement the law whose inverse hyperbolic sine is uniform, on
    ``[low, high]``.

    Args:
        low: The lower bound.
        high: The upper bound, at least ``low``.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant bound is not valid.

    Example usage:

    ```pycon

    >>> from startorch.laws import AsinhUniform
    >>> AsinhUniform(-100.0, 100.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"low": REAL, "high": REAL}

    def __init__(
        self,
        low: Expr | str | float | torch.Tensor | list | dict,
        high: Expr | str | float | torch.Tensor | list | dict,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, low=low, high=high)

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        return torch.rand(shape, generator=generator, device=device)

    @override
    def transform(self, noise: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        asinh_low = low.asinh()
        values = (noise * (high.asinh() - asinh_low) + asinh_low).sinh()
        return values.clamp(low, high)

    @override
    def log_prob(self, value: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        inside = (value >= low) & (value <= high)
        density = -(high.asinh() - low.asinh()).log() - 0.5 * torch.log1p(value * value)
        return torch.where(inside, density, -math.inf)

    @override
    def relations(self, low: torch.Tensor, high: torch.Tensor) -> list[tuple[torch.Tensor, str]]:
        return [((low <= high).all(), "`low` has to be lower or equal to `high`")]


class Integer(Law):
    r"""Implement the uniform law on the integers of ``[low, high)``.

    The noise has the data type ``float64``, which some devices do not
    support.

    Args:
        low: The lower bound, an integer.
        high: The upper bound, excluded, an integer greater than
            ``low``.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant bound is not an integer, ``low`` is not
            lower than ``high`` or ``high - low`` is greater than
            ``2**53``.

    Example usage:

    ```pycon

    >>> from startorch.laws import Integer
    >>> Integer(2, 3).sample(3)
    tensor([2, 2, 2])

    ```
    """

    kind: ClassVar[Kind] = "int"
    domains: ClassVar[dict[str, Domain]] = {"low": INTEGER, "high": INTEGER}

    def __init__(
        self,
        low: Expr | str | float | torch.Tensor | list | dict,
        high: Expr | str | float | torch.Tensor | list | dict,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, low=low, high=high)

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        return torch.rand(shape, generator=generator, dtype=torch.float64, device=device)

    @override
    def cast(self, value: torch.Tensor) -> torch.Tensor:
        # the default floating data type would round large integers
        return value

    @override
    def transform(self, noise: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        low = low.long()
        return (noise * (high.long() - low)).long() + low

    @override
    def log_prob(self, value: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        inside = (value >= low) & (value < high)
        density = -torch.log((high - low).to(torch.get_default_dtype()))
        return torch.where(inside, density, -math.inf)

    @override
    def relations(self, low: torch.Tensor, high: torch.Tensor) -> list[tuple[torch.Tensor, str]]:
        width = high.long() - low.long()
        return [
            ((low < high).all(), "`low` has to be lower than `high`"),
            # a negative width is an overflow of int64
            (((width >= 0) & (width <= 2**53)).all(), "`high - low` has to be at most 2**53"),
        ]
