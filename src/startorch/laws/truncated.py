r"""Contain the law that truncates another law."""

from __future__ import annotations

__all__ = ["Truncated"]

import math
from typing import TYPE_CHECKING

import torch
from typing_extensions import override

from startorch.core.expr import as_expr
from startorch.core.law import Law
from startorch.utils.domain import Domain
from startorch.utils.standard import invert_uniform

if TYPE_CHECKING:
    from startorch.core.expr import Expr
    from startorch.core.keys import Keys

    Parameter = Expr | str | float | torch.Tensor | list | dict

# a bound can be infinite; ``nan`` fails the check of the order
_BOUND = Domain(finite=False)


class Truncated(Law):
    r"""Implement a law truncated to an interval.

    The values are obtained by inverting a uniform noise, so the
    truncated law keeps its noise when its parameters or its bounds
    change. The computations use ``float64``, which some devices do not
    support.

    The laws that can be truncated are ``Normal``, ``HalfNormal``,
    ``LogNormal``, ``Cauchy``, ``HalfCauchy``, ``Exponential``,
    ``Laplace``, ``Pareto`` and ``Weibull``, and any law that implements
    ``truncation``.

    Args:
        law: The law or its configuration.
        low: The minimum value. It can be ``-inf``.
        high: The maximum value. It can be ``inf``.

    Raises:
        TypeError: if ``law`` is not a law that can be truncated, or a
            bound does not give an expression.
        ValueError: if constant bounds are ``nan``, not ordered or
            outside the support of the law. At sampling, if the interval
            has no representable probability mass.

    Example usage:

    ```pycon

    >>> from startorch.laws import Normal, Truncated
    >>> values = Truncated(Normal(), low=2.0, high=3.0).sample(100, rng=1)
    >>> bool(((values >= 2.0) & (values <= 3.0)).all())
    True

    ```
    """

    _law: Law

    noise_kind = "uniform"
    noise_dtype = torch.float64

    def __init__(
        self,
        law: Law | dict,
        low: Parameter = -math.inf,
        high: Parameter = math.inf,
    ) -> None:
        expr = as_expr(law)
        if not isinstance(expr, Law) or type(expr).truncation is Law.truncation:
            msg = (
                f"`law` has to be a law that can be truncated (received {type(expr).__qualname__})"
            )
            raise TypeError(msg)
        self._law: Law = expr
        super().__init__(
            shape=expr._shape,
            axes=expr._axes,
            **expr.inputs,
            low=low,
            high=high,
        )

    @property
    @override
    def parameter_domains(self) -> dict[str, Domain]:
        return {**self._law.parameter_domains, "low": _BOUND, "high": _BOUND}

    @override
    def noise(self, shape: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        return keys.uniform(shape, dtype=torch.float64)

    @override
    def transform(self, noise: torch.Tensor, *args: torch.Tensor) -> torch.Tensor:
        *parameters, low, high = args
        dtype = torch.get_default_dtype()
        truncation = self._law.truncation(*(value.to(noise.dtype) for value in parameters))
        # 0 would give an infinite value for an unbounded interval
        uniform = noise.clamp(min=torch.finfo(noise.dtype).eps / 2)
        standard = invert_uniform(
            truncation.law,
            uniform,
            truncation.forward(low.to(noise.dtype)),
            truncation.forward(high.to(noise.dtype)),
        )
        values = truncation.inverse(standard)
        if not torch.isfinite(values).all():
            msg = "The interval [`low`, `high`] has no representable probability mass"
            raise ValueError(msg)
        # absorb the rounding of the values that are on a bound
        return values.to(dtype).clamp(low, high)

    @override
    def log_prob(self, value: torch.Tensor, *args: torch.Tensor) -> torch.Tensor:
        *parameters, low, high = args
        truncation = self._law.truncation(*(item.double() for item in parameters))
        law = truncation.law
        z_low = truncation.forward(low.double()).clamp(min=law.low)
        z_high = truncation.forward(high.double()).clamp(min=law.low)
        mass = torch.where(
            law.cdf(z_low) > 0.5,
            law.sf(z_low) - law.sf(z_high),
            law.cdf(z_high) - law.cdf(z_low),
        )
        density = self._law.log_prob(value, *parameters) - mass.log().to(value.dtype)
        return density.where((value >= low) & (value <= high), -torch.inf)

    @override
    def relations(self, *args: torch.Tensor) -> list[tuple[torch.Tensor, str]]:
        *parameters, low, high = args
        truncation = self._law.truncation(*(value.double() for value in parameters))
        support = truncation.law.low
        conditions = [
            *self._law.relations(*parameters),
            ((low <= high).all(), "`low` has to be lower or equal to `high`"),
        ]
        if support > -math.inf:
            inside = (truncation.forward(high.double()) > support).all()
            conditions.append((inside, "`high` has to be greater than the lower end of the law"))
        return conditions
