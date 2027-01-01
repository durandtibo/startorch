r"""Contain the von Mises law."""

from __future__ import annotations

__all__ = ["VonMises"]

import math
from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import RejectionLaw
from startorch.utils.domain import REAL, Domain

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys

    Parameter = Expr | str | float | torch.Tensor | list | dict


class VonMises(RejectionLaw):
    r"""Implement the von Mises law, the analogue of the Normal law for
    angles.

    The values are angles in radians in ``[-pi, pi]``. They are sampled
    with the rejection algorithm of Best and Fisher in ``float64``, which
    some devices do not support.

    Args:
        loc: The mean angle.
        concentration: The concentration around the mean, non-negative.
            0 gives the uniform law on the circle.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import VonMises
    >>> VonMises(concentration=4.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"loc": REAL, "concentration": Domain(low=0.0)}

    def __init__(
        self,
        loc: Parameter = 0.0,
        concentration: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, loc=loc, concentration=concentration)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        loc, concentration = (value.to(torch.float64) for value in parameters)
        # a smaller concentration gives the uniform law, and it cannot be a divisor
        kappa = concentration.clamp(min=1e-8)
        tau = 1.0 + (1.0 + 4.0 * kappa**2).sqrt()
        rho = (tau - (2.0 * tau).sqrt()) / (2.0 * kappa)
        # the first order expansion avoids the cancellation in ``rho``
        r = torch.where(kappa < 1e-5, 1.0 / kappa + kappa, (1.0 + rho**2) / (2.0 * rho))
        angle = torch.zeros(shape, dtype=torch.float64, device=keys.device)
        pending = torch.ones(shape, dtype=torch.bool, device=keys.device)
        site = keys.site(shape)
        every = torch.arange(angle.numel(), device=keys.device)
        attempt = 0
        while pending.any():
            u1, u2, u3 = site.uniforms(every, attempt=attempt, num=3).reshape(3, *shape)
            attempt += 1
            z = torch.cos(math.pi * u1)
            f = ((1.0 + r * z) / (r + z)).clamp(-1.0, 1.0)
            c = kappa * (r - f)
            accept = pending & ((c * (2.0 - c) > u2) | ((c / u2).log() + 1.0 >= c))
            angle = torch.where(accept, torch.acos(f).copysign(u3 - 0.5), angle)
            pending = pending & ~accept
        angle = torch.remainder(loc + angle + math.pi, 2.0 * math.pi) - math.pi
        return angle.to(torch.get_default_dtype())

    @override
    def log_prob(
        self, value: torch.Tensor, loc: torch.Tensor, concentration: torch.Tensor
    ) -> torch.Tensor:
        # ``i0e(k) = exp(-k) * i0(k)`` does not overflow
        return (
            concentration * (torch.cos(value - loc) - 1.0)
            - torch.special.i0e(concentration).log()
            - math.log(2.0 * math.pi)
        )
