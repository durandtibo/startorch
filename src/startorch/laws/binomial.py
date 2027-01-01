r"""Contain the Binomial law."""

from __future__ import annotations

__all__ = ["Binomial"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import RejectionLaw
from startorch.laws.samplers import binomial
from startorch.utils.domain import (
    NON_NEGATIVE_INTEGER,
    PROBABILITY,
    Domain,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys
    from startorch.core.var import Kind

    Parameter = Expr | str | float | torch.Tensor | list | dict


class Binomial(RejectionLaw):
    r"""Implement the binomial law: the number of successes of
    independent trials.

    Args:
        num_trials: The number of trials, a non-negative integer.
        prob: The probability of success, in ``[0, 1]``.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import Binomial
    >>> Binomial(num_trials=5).sample(3, rng=1).dtype
    torch.int64

    ```
    """

    kind: ClassVar[Kind] = "int"
    domains: ClassVar[dict[str, Domain]] = {"num_trials": NON_NEGATIVE_INTEGER, "prob": PROBABILITY}

    def __init__(
        self,
        num_trials: Parameter = 1,
        prob: Parameter = 0.5,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, num_trials=num_trials, prob=prob)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        del shape  # the parameters have the shape of the values
        num_trials, prob = parameters
        return binomial(num_trials, prob, keys)

    @override
    def log_prob(
        self, value: torch.Tensor, num_trials: torch.Tensor, prob: torch.Tensor
    ) -> torch.Tensor:
        law = torch.distributions.Binomial(num_trials, prob, validate_args=False)
        return law.log_prob(value).where((value >= 0) & (value <= num_trials), -torch.inf)
