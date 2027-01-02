r"""Contain the NegativeBinomial law."""

from __future__ import annotations

__all__ = ["NegativeBinomial"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import RejectionLaw
from startorch.laws.samplers import log_standard_gamma, poisson
from startorch.utils.domain import (
    POSITIVE,
    POSITIVE_PROBABILITY,
    Domain,
)
from startorch.utils.validation import validate_all_finite

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys
    from startorch.core.var import Kind

    Parameter = Expr | str | float | torch.Tensor | list | dict


class NegativeBinomial(RejectionLaw):
    r"""Implement the negative binomial law: the number of failures
    before a number of successes.

    Args:
        num_successes: The number of successes, greater than 0.
        prob: The probability of success, in ``(0, 1]``.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain, or at
            sampling if a parameter is not in its domain or a drawn rate
            is not finite.

    Example usage:

    ```pycon

    >>> from startorch.laws import NegativeBinomial
    >>> NegativeBinomial(num_successes=5.0).sample(3, rng=1).dtype
    torch.int64

    ```
    """

    kind: ClassVar[Kind] = "int"
    domains: ClassVar[dict[str, Domain]] = {"num_successes": POSITIVE, "prob": POSITIVE_PROBABILITY}

    # the Gamma and the Poisson draws share their noise, whose numbering a batch of steps changes
    draws_steps_at_once: ClassVar[bool] = False

    def __init__(
        self,
        num_successes: Parameter = 1.0,
        prob: Parameter = 0.5,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, num_successes=num_successes, prob=prob)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        del shape  # the parameters have the shape of the values
        num_successes, prob = parameters
        gamma = log_standard_gamma(num_successes, keys.fork("rate")).exp()
        rate = gamma * (1 - prob) / prob
        validate_all_finite(rate, "rate")
        return poisson(rate, keys.fork("value"))

    @override
    def log_prob(
        self, value: torch.Tensor, num_successes: torch.Tensor, prob: torch.Tensor
    ) -> torch.Tensor:
        law = torch.distributions.NegativeBinomial(num_successes, 1 - prob, validate_args=False)
        return law.log_prob(value).where(value >= 0, -torch.inf)
