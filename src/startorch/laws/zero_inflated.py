r"""Contain the law that adds zeros to another law."""

from __future__ import annotations

__all__ = ["ZeroInflated"]

from typing import TYPE_CHECKING

import torch
from typing_extensions import override

from startorch.core.expr import as_expr
from startorch.core.law import Law, RejectionLaw
from startorch.core.var import Var
from startorch.utils.domain import PROBABILITY, Domain

if TYPE_CHECKING:
    from collections.abc import Mapping

    from startorch.core.expr import Expr

    Parameter = Expr | str | float | torch.Tensor | list | dict


class ZeroInflated(RejectionLaw):
    r"""Implement a zero-inflated law: a value is 0 with a given
    probability, and otherwise it is drawn from another law.

    The zeros are drawn before the values of ``law``, so the values keep
    their noise when ``zero_prob`` changes if ``law`` is written as noise
    then transform. It is not sampled as noise then transform itself,
    because ``law`` may be sampled by rejection, such as ``Poisson``.

    The log probability of 0 adds the probability of a zero of ``law``
    for a law of integers. For a law of floating values, 0 is a point
    mass of probability ``zero_prob``, and the log probability of 0 is its
    logarithm if ``zero_prob`` is greater than 0.

    Args:
        law: The law or its configuration. Its values have no other
            dimension than the event shape, so a law of vectors or
            ``Categorical`` is not supported.
        zero_prob: The probability of a zero, in ``[0, 1]``.

    Raises:
        TypeError: if ``law`` is not a supported law or ``zero_prob`` does
            not give an expression.
        ValueError: if a constant ``zero_prob`` is not in ``[0, 1]``.

    Example usage:

    ```pycon

    >>> from startorch.laws import Poisson, ZeroInflated
    >>> ZeroInflated(Poisson(rate=3.0), zero_prob=1.0).sample(4, rng=1)
    tensor([0, 0, 0, 0])

    ```
    """

    _law: Law

    def __init__(self, law: Law | dict, zero_prob: Parameter = 0.5) -> None:
        expr = as_expr(law)
        if (
            not isinstance(expr, Law)
            or expr.core_ndim
            or type(expr).core_shape is not Law.core_shape
            or "zero_prob" in expr.parameter_domains
        ):
            msg = (
                "`law` has to be a law without other dimension than the event shape "
                f"(received {type(expr).__qualname__})"
            )
            raise TypeError(msg)
        self._law: Law = expr
        super().__init__(shape=expr._shape, time=expr._time, **expr.inputs, zero_prob=zero_prob)

    @property
    @override
    def parameter_domains(self) -> dict[str, Domain]:
        return {**self._law.parameter_domains, "zero_prob": PROBABILITY}

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        var = super().infer(variables)
        inner = self._law.infer(
            {name: value for name, value in variables.items() if name != "zero_prob"}
        )
        return Var(inner.kind, var.shape, var.time, categories=inner.categories)

    @override
    def cast(self, value: torch.Tensor) -> torch.Tensor:
        return self._law.cast(value)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        generator: torch.Generator,
        device: torch.device,
    ) -> torch.Tensor:
        *inner, zero_prob = parameters
        zero = torch.rand(shape, generator=generator, device=device) < zero_prob
        values = self._law.draw(shape, inner, generator=generator, device=device)
        return values.masked_fill(zero, 0)

    @override
    def log_prob(self, value: torch.Tensor, *args: torch.Tensor) -> torch.Tensor:
        *inner, zero_prob = args
        zero_prob = zero_prob.to(torch.get_default_dtype())
        density = self._law.log_prob(value, *inner) + torch.log1p(-zero_prob)
        if self._law.kind == "int":
            at_zero = torch.logaddexp(zero_prob.log(), density)
        else:
            at_zero = zero_prob.log().where(zero_prob > 0, density)
        return torch.where(value == 0, at_zero, density)

    @override
    def relations(self, *args: torch.Tensor) -> list[tuple[torch.Tensor, str]]:
        *inner, _ = args
        return self._law.relations(*inner)
