r"""Contain the law of the weights of the Dirichlet and Pitman-Yor
processes."""

from __future__ import annotations

__all__ = ["StickBreaking"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_ge, validate_int
from typing_extensions import override

from startorch.core.law import RejectionLaw
from startorch.laws.samplers import log_standard_gamma
from startorch.utils.domain import PROBABILITY, REAL, Domain

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys
    from startorch.core.var import Var

    Parameter = Expr | str | float | torch.Tensor | list | dict


class StickBreaking(RejectionLaw):
    r"""Implement the weights of the Pitman-Yor process by stick
    breaking, truncated to ``num_sticks`` weights. A discount of 0 gives
    the Dirichlet process.

    The weight ``k`` is a part ``v[k]`` of what remains of a stick of
    length 1, where ``v[k]`` follows a
    ``Beta(1 - discount, concentration + (k + 1) * discount)`` law. The
    last weight is all that remains, so the weights sum to 1.

    Args:
        num_sticks: The number of weights, at least 1.
        concentration: The concentration, greater than ``-discount``. A
            higher value spreads the mass over more weights.
        discount: The discount, in ``[0, 1)``. A higher value gives a
            heavier tail.
        shape: The event shape, before the weights. ``None`` means the
            shape of the parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if ``num_sticks`` is not an integer or a parameter
            does not give an expression.
        ValueError: if ``num_sticks`` is lower than 1 or a constant
            parameter is not valid.

    Example usage:

    ```pycon

    >>> from startorch.laws import StickBreaking
    >>> StickBreaking(num_sticks=10, concentration=2.0).sample(3, rng=1).shape
    torch.Size([3, 10])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {"concentration": REAL, "discount": PROBABILITY}

    def __init__(
        self,
        num_sticks: int,
        concentration: Parameter = 1.0,
        discount: Parameter = 0.0,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        validate_int(num_sticks, name="num_sticks")
        validate_ge(num_sticks, 1, name="num_sticks")
        self._num_sticks = int(num_sticks)
        super().__init__(shape=shape, axes=axes, concentration=concentration, discount=discount)

    @override
    def core_shape(self, variables: Mapping[str, Var]) -> tuple[int, ...]:
        del variables  # the number of weights is not a parameter
        return (self._num_sticks,)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        concentration, discount = parameters
        first, second = _beta_parameters(concentration, discount, shape[-1] - 1)
        # the logarithms of the gamma values, so that small parts do not underflow
        one = log_standard_gamma(first, keys.fork("first"))
        other = log_standard_gamma(second, keys.fork("second"))
        total = torch.logaddexp(one, other)
        remaining = torch.nn.functional.pad((other - total).cumsum(dim=-1), (1, 0))
        parts = torch.nn.functional.pad(one - total, (0, 1))
        return (parts + remaining).exp()

    @override
    def log_prob(
        self, value: torch.Tensor, concentration: torch.Tensor, discount: torch.Tensor
    ) -> torch.Tensor:
        # the sum of the weights from each one, which does not cancel as 1 - cumsum
        tails = value.flip(-1).cumsum(dim=-1).flip(-1)
        inside = (value >= 0).all(dim=-1) & ((tails[..., 0] - 1).abs() <= 1e-4)
        parts = value[..., :-1] / tails[..., :-1]
        first, second = _beta_parameters(concentration, discount, value.shape[-1] - 1)
        law = torch.distributions.Beta(first, second, validate_args=False)
        # the derivative of a weight with respect to its part is what remains of the stick
        density = (law.log_prob(parts) - tails[..., :-1].log()).sum(dim=-1)
        return density.where(inside, -torch.inf)

    @override
    def relations(
        self, concentration: torch.Tensor, discount: torch.Tensor
    ) -> list[tuple[torch.Tensor, str]]:
        return [
            ((discount < 1).all(), "`discount` has to be lower than 1"),
            (
                (concentration > -discount).all(),
                "`concentration` has to be greater than -`discount`",
            ),
        ]


def _beta_parameters(
    concentration: torch.Tensor, discount: torch.Tensor, num_parts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Get the parameters of the beta law of each part of a stick.

    Args:
        concentration: The concentration.
        discount: The discount.
        num_parts: The number of parts.

    Returns:
        The two parameters, with a last dimension of size ``num_parts``.
    """
    concentration, discount = torch.broadcast_tensors(concentration, discount)
    index = torch.arange(1, num_parts + 1, dtype=discount.dtype, device=discount.device)
    first = (1.0 - discount).unsqueeze(-1).expand(*discount.shape, num_parts)
    second = concentration.unsqueeze(-1) + index * discount.unsqueeze(-1)
    return first.contiguous(), second.contiguous()
