r"""Contain the table of the continuous laws and the inversion of the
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
]

import math
from typing import TYPE_CHECKING, NamedTuple

import torch

if TYPE_CHECKING:
    from collections.abc import Callable


class Law(NamedTuple):
    r"""Describe the standardized form of a continuous law.

    Attributes:
        cdf: The cumulative distribution function.
        icdf: The inverse of ``cdf``.
        sf: The survival function ``1 - cdf``.
        isf: The inverse of ``sf``.
        low: The lower bound of the support.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.utils.standard import NORMAL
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
    >>> from startorch.utils.standard import NORMAL, invert_uniform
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
