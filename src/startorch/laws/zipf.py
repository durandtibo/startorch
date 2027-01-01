r"""Contain the Zipf law."""

from __future__ import annotations

__all__ = ["Zipf"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import RejectionLaw
from startorch.utils.domain import Domain

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys
    from startorch.core.var import Kind

    Parameter = Expr | str | float | torch.Tensor | list | dict

# the larger values are rejected, so the values fit in int64
_MAX_VALUE = 2.0**62


class Zipf(RejectionLaw):
    r"""Implement the Zipf law: the value ``k >= 1`` has a probability
    proportional to ``k ** -exponent``.

    The values are sampled with the rejection algorithm of Devroye in
    ``float64``, which some devices do not support. The values above
    ``2 ** 62`` are rejected, which only matters for an exponent close to
    1.

    For a Zipf law over a finite number of ranks, use ``Categorical``
    with the weights ``ranks ** -exponent``.

    Args:
        exponent: The exponent, greater than 1.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if ``exponent`` does not give an expression.
        ValueError: if a constant ``exponent`` is not greater than 1.

    Example usage:

    ```pycon

    >>> from startorch.laws import Zipf
    >>> values = Zipf(exponent=2.0).sample(100, rng=1)
    >>> int(values.min())
    1

    ```
    """

    kind: ClassVar[Kind] = "int"
    domains: ClassVar[dict[str, Domain]] = {"exponent": Domain(low=1.0, low_inclusive=False)}

    def __init__(
        self,
        exponent: Parameter = 2.0,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, exponent=exponent)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        excess = parameters[0].to(torch.float64) - 1.0
        bound = torch.pow(2.0, excess)
        values = torch.ones(shape, dtype=torch.float64, device=keys.device)
        pending = torch.ones(shape, dtype=torch.bool, device=keys.device)
        site = keys.site(shape)
        every = torch.arange(values.numel(), device=keys.device)
        attempt = 0
        while pending.any():
            u, v = site.uniforms(every, attempt=attempt, num=2).reshape(2, *shape)
            attempt += 1
            proposal = torch.pow(1.0 - u, -1.0 / excess).floor()
            t = torch.pow(1.0 + 1.0 / proposal, excess)
            accept = (
                pending
                & (proposal <= _MAX_VALUE)
                & (v * proposal * (t - 1.0) / (bound - 1.0) <= t / bound)
            )
            values = torch.where(accept, proposal, values)
            pending = pending & ~accept
        return values.long()

    @override
    def log_prob(self, value: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
        ranks = value.to(exponent.dtype)
        zeta = torch.special.zeta(exponent.double(), 1.0).to(exponent.dtype)
        return (-exponent * ranks.clamp(min=1).log() - zeta.log()).where(value >= 1, -torch.inf)
