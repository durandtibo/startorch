r"""Contain the Bernoulli law."""

from __future__ import annotations

__all__ = ["Bernoulli"]

from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import Law
from startorch.utils.domain import PROBABILITY, Domain

if TYPE_CHECKING:
    from collections.abc import Mapping

    from startorch.core.expr import Expr
    from startorch.core.var import Kind, Var


class Bernoulli(Law):
    r"""Implement the Bernoulli law: the values are 0 or 1.

    Args:
        prob: The probability of 1, in ``[0, 1]``.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if ``prob`` does not give an expression.
        ValueError: if a constant ``prob`` is not in ``[0, 1]``.

    Example usage:

    ```pycon

    >>> from startorch.laws import Bernoulli
    >>> Bernoulli(prob=1.0).sample(3)
    tensor([1, 1, 1])

    ```
    """

    kind: ClassVar[Kind] = "int"
    domains: ClassVar[dict[str, Domain]] = {"prob": PROBABILITY}

    def __init__(
        self,
        prob: Expr | str | float | torch.Tensor | list | dict = 0.5,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, prob=prob)

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        return replace(super().infer(variables), categories=2)

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        return torch.rand(shape, generator=generator, device=device)

    @override
    def transform(self, noise: torch.Tensor, prob: torch.Tensor) -> torch.Tensor:
        return (noise < prob).long()

    @override
    def log_prob(self, value: torch.Tensor, prob: torch.Tensor) -> torch.Tensor:
        law = torch.distributions.Bernoulli(probs=prob, validate_args=False)
        density = law.log_prob(value.to(prob.dtype))
        return density.where((value == 0) | (value == 1), -torch.inf)
