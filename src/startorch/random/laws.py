r"""Contain the table of the continuous laws and the sampler of the
truncated laws.

Each law is described by its standardized form (location 0 and scale 1)
in float64. ``cdf`` and ``icdf`` are accurate in the lower tail, ``sf``
(survival) and ``isf`` (inverse survival) in the upper tail.
"""

from __future__ import annotations

__all__ = [
    "CAUCHY",
    "EXPONENTIAL",
    "HALF_CAUCHY",
    "HALF_NORMAL",
    "LAPLACE",
    "NORMAL",
    "Law",
    "invert_uniform",
    "sample_between",
    "sample_truncated",
]

import math
from typing import TYPE_CHECKING, NamedTuple

import torch

from startorch.utils.device import get_device
from startorch.utils.validation import validate_ordered, validate_same_shape

if TYPE_CHECKING:
    from collections.abc import Callable


class Law(NamedTuple):
    r"""Describe the standardized form of a continuous law.

    Args:
        cdf: The cumulative distribution function.
        icdf: The inverse of ``cdf``.
        sf: The survival function ``1 - cdf``.
        isf: The inverse of ``sf``.
        low: The lower bound of the support.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random.laws import NORMAL
    >>> NORMAL.cdf(torch.tensor(0.0, dtype=torch.float64))
    tensor(0.5000, dtype=torch.float64)

    ```
    """

    cdf: Callable[[torch.Tensor], torch.Tensor]
    icdf: Callable[[torch.Tensor], torch.Tensor]
    sf: Callable[[torch.Tensor], torch.Tensor]
    isf: Callable[[torch.Tensor], torch.Tensor]
    low: float = -math.inf


# ``torch.special.ndtr`` returns 0 in the far tail, ``log_ndtr`` does not.
NORMAL = Law(
    cdf=lambda z: torch.special.log_ndtr(z).exp(),
    icdf=torch.special.ndtri,
    sf=lambda z: torch.special.log_ndtr(-z).exp(),
    isf=lambda p: -torch.special.ndtri(p),
)

HALF_NORMAL = Law(
    cdf=lambda z: torch.erf(z / math.sqrt(2.0)),
    icdf=lambda p: math.sqrt(2.0) * torch.erfinv(p),
    sf=lambda z: torch.erfc(z / math.sqrt(2.0)),
    isf=lambda p: -torch.special.ndtri(p / 2.0),
    low=0.0,
)

# atan2(1, -z) / pi is the cdf without the cancellation of 0.5 + atan(z) / pi
CAUCHY = Law(
    cdf=lambda z: torch.atan2(torch.ones_like(z), -z) / math.pi,
    icdf=lambda p: -1.0 / torch.tan(math.pi * p),
    sf=lambda z: torch.atan2(torch.ones_like(z), z) / math.pi,
    isf=lambda p: 1.0 / torch.tan(math.pi * p),
)

HALF_CAUCHY = Law(
    cdf=lambda z: torch.atan(z) * 2.0 / math.pi,
    icdf=lambda p: torch.tan(p * math.pi / 2.0),
    sf=lambda z: torch.atan2(torch.ones_like(z), z) * 2.0 / math.pi,
    isf=lambda p: 1.0 / torch.tan(p * math.pi / 2.0),
    low=0.0,
)

LAPLACE = Law(
    cdf=lambda z: torch.where(z < 0, 0.5 * torch.exp(z), 1.0 - 0.5 * torch.exp(-z)),
    icdf=lambda p: torch.where(p < 0.5, torch.log(2.0 * p), -torch.log(2.0 * (1.0 - p))),
    sf=lambda z: torch.where(z < 0, 1.0 - 0.5 * torch.exp(z), 0.5 * torch.exp(-z)),
    isf=lambda p: torch.where(p < 0.5, -torch.log(2.0 * p), torch.log(2.0 * (1.0 - p))),
)

EXPONENTIAL = Law(
    cdf=lambda z: -torch.expm1(-z),
    icdf=lambda p: -torch.log1p(-p),
    sf=lambda z: torch.exp(-z),
    isf=lambda p: -torch.log(p),
    low=0.0,
)


def sample_truncated(
    law: Law,
    *,
    loc: float | torch.Tensor,
    scale: float | torch.Tensor,
    min_value: float | torch.Tensor,
    max_value: float | torch.Tensor,
    size: list[int] | tuple[int, ...],
    rng: torch.Generator | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    r"""Sample values from a law truncated to an interval.

    The values are obtained by inverting a uniform sample with the
    survival function when the lower bound is in the upper half of the
    law, and with the cumulative distribution function otherwise.

    Args:
        law: The standardized law.
        loc: The location. It is a number or a tensor of shape
            ``size``.
        scale: The scale, greater than 0. It is a number or a tensor
            of shape ``size``.
        min_value: The minimum value. It is a number or a tensor of
            shape ``size``.
        max_value: The maximum value, greater or equal to
            ``min_value``. It is a number or a tensor of shape
            ``size``.
        size: The shape of the output.
        rng: An optional random number generator.
        dtype: The floating data type of the output. ``None`` means
            the default floating data type. ``float64`` keeps the
            precision of values that are transformed afterwards.

    Returns:
        A tensor of shape ``size`` with the data type ``dtype``, on
            the device of ``rng``.

    Raises:
        ValueError: if the interval has no probability mass that can
            be represented in float64.

    Example usage:

    ```pycon

    >>> from startorch.random.laws import NORMAL, sample_truncated
    >>> sample_truncated(
    ...     NORMAL, loc=0.0, scale=1.0, min_value=9.0, max_value=10.0, size=(2, 3)
    ... )
    tensor([[...]])

    ```
    """
    values = _invert_uniform(
        law,
        loc=loc,
        scale=scale,
        min_value=min_value,
        max_value=max_value,
        size=size,
        rng=rng,
    )
    if not torch.isfinite(values).all():
        msg = (
            "Cannot sample from the truncated law: the interval "
            "[`min_value`, `max_value`] has no representable probability mass"
        )
        raise ValueError(msg)
    dtype = torch.get_default_dtype() if dtype is None else dtype
    values = values.to(dtype)
    # absorb the rounding of the values that are on a bound
    return values.clamp(
        min=torch.as_tensor(min_value, dtype=dtype, device=values.device),
        max=torch.as_tensor(max_value, dtype=dtype, device=values.device),
    )


def sample_between(
    law: Law,
    loc: torch.Tensor,
    scale: torch.Tensor,
    *,
    min_value: torch.Tensor | None = None,
    max_value: torch.Tensor | None = None,
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Sample values from a law with optional bounds given as tensors.

    Args:
        law: The standardized law.
        loc: The location.
        scale: The scale, greater than 0.
        min_value: The optional minimum value, with the shape of
            ``loc``.
        max_value: The optional maximum value, with the shape of
            ``loc``.
        rng: An optional random number generator.

    Returns:
        A tensor with the shape of ``loc``.

    Raises:
        ValueError: if the shapes differ, if ``min_value`` is higher
            than ``max_value`` or if the interval has no representable
            probability mass.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random.laws import NORMAL, sample_between
    >>> sample_between(NORMAL, torch.zeros(3), torch.ones(3), min_value=torch.ones(3))
    tensor([...])

    ```
    """
    low = torch.full_like(loc, -math.inf, dtype=torch.float64) if min_value is None else min_value
    high = torch.full_like(loc, math.inf, dtype=torch.float64) if max_value is None else max_value
    validate_same_shape(loc=loc, scale=scale, min_value=low, max_value=high)
    validate_ordered(low, high, "min_value", "max_value")
    return sample_truncated(
        law, loc=loc, scale=scale, min_value=low, max_value=high, size=loc.shape, rng=rng
    )


def _invert_uniform(
    law: Law,
    *,
    loc: float | torch.Tensor,
    scale: float | torch.Tensor,
    min_value: float | torch.Tensor,
    max_value: float | torch.Tensor,
    size: list[int] | tuple[int, ...],
    rng: torch.Generator | None = None,
) -> torch.Tensor:
    r"""Invert a uniform sample on the interval of a truncated law.

    Args:
        law: The standardized law.
        loc: The location.
        scale: The scale.
        min_value: The minimum value.
        max_value: The maximum value.
        size: The shape of the output.
        rng: An optional random number generator.

    Returns:
        The values in float64, before the rounding to the bounds. A
            value is not finite if the interval has no representable
            probability mass.
    """
    device = get_device(rng)
    u = torch.rand(size, generator=rng, dtype=torch.float64, device=device)
    # 0 would give an infinite value for an unbounded interval
    u = u.clamp(min=torch.finfo(torch.float64).eps / 2)
    loc, scale, min_value, max_value = (
        torch.as_tensor(value, dtype=torch.float64, device=u.device)
        for value in (loc, scale, min_value, max_value)
    )
    low = (min_value - loc) / scale
    high = (max_value - loc) / scale
    return loc + scale * invert_uniform(law, u, low, high)


def invert_uniform(
    law: Law, uniform: torch.Tensor, low: torch.Tensor, high: torch.Tensor
) -> torch.Tensor:
    r"""Map uniform values to values of a truncated standardized law.

    The survival function is inverted when the lower bound is in the
    upper half of the law, and the cumulative distribution function
    otherwise.

    Args:
        law: The standardized law.
        uniform: Values in ``(0, 1)``, in float64.
        low: The minimum value of the standardized law.
        high: The maximum value.

    Returns:
        The values. A value is not finite if the interval has no
            representable probability mass.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.random.laws import NORMAL, invert_uniform
    >>> half = torch.tensor(0.5, dtype=torch.float64)
    >>> invert_uniform(NORMAL, half, -half, half)
    tensor(0., dtype=torch.float64)

    ```
    """
    low = low.clamp(min=law.low)
    high = high.clamp(min=law.low)
    cdf_low, cdf_high = law.cdf(low), law.cdf(high)
    sf_low, sf_high = law.sf(low), law.sf(high)
    return torch.where(
        cdf_low > 0.5,
        law.isf(sf_high + uniform * (sf_low - sf_high)),
        law.icdf(cdf_low + uniform * (cdf_high - cdf_low)),
    )
