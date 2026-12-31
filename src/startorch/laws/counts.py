r"""Contain the laws of counts."""

from __future__ import annotations

__all__ = ["Binomial", "NegativeBinomial", "Poisson"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import RejectionLaw
from startorch.utils.domain import (
    NON_NEGATIVE_INTEGER,
    POSITIVE,
    POSITIVE_PROBABILITY,
    PROBABILITY,
    Domain,
)
from startorch.utils.validation import validate_all_finite

if TYPE_CHECKING:
    from startorch.core.expr import Expr
    from startorch.core.var import Kind

    Parameter = Expr | str | float | torch.Tensor | list | dict


class Binomial(RejectionLaw):
    r"""Implement the binomial law: the number of successes of independent trials.

    Args:
        num_trials: The number of trials, a non-negative integer.
        prob: The probability of success, in ``[0, 1]``.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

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
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, num_trials=num_trials, prob=prob)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        generator: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        num_trials, prob = parameters
        return torch.binomial(num_trials, prob, generator=generator).long()

    @override
    def log_prob(
        self, value: torch.Tensor, num_trials: torch.Tensor, prob: torch.Tensor
    ) -> torch.Tensor:
        law = torch.distributions.Binomial(num_trials, prob, validate_args=False)
        return law.log_prob(value).where((value >= 0) & (value <= num_trials), -torch.inf)


class NegativeBinomial(RejectionLaw):
    r"""Implement the negative binomial law: the number of failures before a
    number of successes.

    Args:
        num_successes: The number of successes, greater than 0.
        prob: The probability of success, in ``(0, 1]``.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import NegativeBinomial
    >>> NegativeBinomial(num_successes=5.0).sample(3, rng=1).dtype
    torch.int64

    ```
    """

    kind: ClassVar[Kind] = "int"
    domains: ClassVar[dict[str, Domain]] = {"num_successes": POSITIVE, "prob": POSITIVE_PROBABILITY}

    def __init__(
        self,
        num_successes: Parameter = 1.0,
        prob: Parameter = 0.5,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, num_successes=num_successes, prob=prob)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        generator: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        num_successes, prob = parameters
        rate = torch._standard_gamma(num_successes, generator=generator) * (1 - prob) / prob
        validate_all_finite(rate, "rate")
        return torch.poisson(rate, generator=generator).long()

    @override
    def log_prob(
        self, value: torch.Tensor, num_successes: torch.Tensor, prob: torch.Tensor
    ) -> torch.Tensor:
        law = torch.distributions.NegativeBinomial(num_successes, 1 - prob, validate_args=False)
        return law.log_prob(value).where(value >= 0, -torch.inf)


class Poisson(RejectionLaw):
    r"""Implement the Poisson law.

    Args:
        rate: The rate, greater than 0.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant parameter is not in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import Poisson
    >>> Poisson(rate=3.0).sample(3, rng=1).dtype
    torch.int64

    ```
    """

    kind: ClassVar[Kind] = "int"
    domains: ClassVar[dict[str, Domain]] = {"rate": POSITIVE}

    def __init__(
        self,
        rate: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, rate=rate)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        generator: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        return torch.poisson(parameters[0], generator=generator).long()

    @override
    def log_prob(self, value: torch.Tensor, rate: torch.Tensor) -> torch.Tensor:
        law = torch.distributions.Poisson(rate, validate_args=False)
        return law.log_prob(value).where(value >= 0, -torch.inf)
