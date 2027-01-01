r"""Contain the beta-binomial law."""

from __future__ import annotations

__all__ = ["BetaBinomial"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import RejectionLaw
from startorch.laws.samplers import binomial, log_standard_gamma
from startorch.utils.domain import NON_NEGATIVE_INTEGER, POSITIVE, Domain

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys
    from startorch.core.var import Kind

    Parameter = Expr | str | float | torch.Tensor | list | dict


class BetaBinomial(RejectionLaw):
    r"""Implement the beta-binomial law: the number of successes of
    trials whose probability of success is drawn from a Beta law.

    Args:
        num_trials: The number of trials, an integer of at least 0.
        alpha: The first shape parameter of the Beta law, greater than 0.
        beta: The second shape parameter, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import BetaBinomial
    >>> BetaBinomial(10, 2.0, 3.0).sample(3, rng=1).shape
    torch.Size([3])

    ```
    """

    kind: ClassVar[Kind] = "int"
    domains: ClassVar[dict[str, Domain]] = {
        "num_trials": NON_NEGATIVE_INTEGER,
        "alpha": POSITIVE,
        "beta": POSITIVE,
    }

    def __init__(
        self,
        num_trials: Parameter = 1,
        alpha: Parameter = 1.0,
        beta: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, num_trials=num_trials, alpha=alpha, beta=beta)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        del shape  # the parameters have the shape of the values
        num_trials, alpha, beta = parameters
        first = log_standard_gamma(alpha, keys.fork("first"))
        second = log_standard_gamma(beta, keys.fork("second"))
        return binomial(num_trials, torch.sigmoid(first - second), keys.fork("trials"))

    @override
    def log_prob(
        self,
        value: torch.Tensor,
        num_trials: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
    ) -> torch.Tensor:
        inside = (value >= 0) & (value <= num_trials)
        count = torch.where(inside, value, torch.zeros_like(value)).to(num_trials.dtype)
        choose = (
            torch.lgamma(num_trials + 1)
            - torch.lgamma(count + 1)
            - torch.lgamma(num_trials - count + 1)
        )
        density = choose + _log_beta(count + alpha, num_trials - count + beta)
        return (density - _log_beta(alpha, beta)).where(inside, -torch.inf)


def _log_beta(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    r"""Compute the logarithm of the Beta function.

    Args:
        first: The first argument, greater than 0.
        second: The second argument, greater than 0.

    Returns:
        The logarithm.
    """
    return torch.lgamma(first) + torch.lgamma(second) - torch.lgamma(first + second)
