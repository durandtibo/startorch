r"""Contain the Integer law."""

from __future__ import annotations

__all__ = ["Integer"]

import math
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.expr import Constant
from startorch.core.law import Law
from startorch.utils.domain import INTEGER, Domain

if TYPE_CHECKING:
    from collections.abc import Mapping

    from startorch.core.expr import Expr
    from startorch.core.var import Kind, Var


class Integer(Law):
    r"""Implement the uniform law on the integers of ``[low, high)``.

    With constant bounds and a ``low`` of at least 0, the values are
    described as categories in ``[0, high)``.

    The noise has the data type ``float64``, which some devices do not
    support.

    Args:
        low: The lower bound, an integer.
        high: The upper bound, excluded, an integer greater than
            ``low``.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if a constant bound is not an integer, ``low`` is not
            lower than ``high`` or ``high - low`` is greater than
            ``2**53``.

    Example usage:

    ```pycon

    >>> from startorch.laws import Integer
    >>> Integer(2, 3).sample(3)
    tensor([2, 2, 2])

    ```
    """

    kind: ClassVar[Kind] = "int"
    domains: ClassVar[dict[str, Domain]] = {"low": INTEGER, "high": INTEGER}

    def __init__(
        self,
        low: Expr | str | float | torch.Tensor | list | dict,
        high: Expr | str | float | torch.Tensor | list | dict,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, low=low, high=high)

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        var = super().infer(variables)
        low, high = self.inputs["low"], self.inputs["high"]
        if (
            not isinstance(low, Constant)
            or not isinstance(high, Constant)
            or (low.tensor < 0).any()
        ):
            return var
        return replace(var, categories=int(high.tensor.max()))

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        return torch.rand(shape, generator=generator, dtype=torch.float64, device=device)

    @override
    def cast(self, value: torch.Tensor) -> torch.Tensor:
        # the default floating data type would round large integers
        return value

    @override
    def transform(self, noise: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        low = low.long()
        return (noise * (high.long() - low)).long() + low

    @override
    def log_prob(self, value: torch.Tensor, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        inside = (value >= low) & (value < high)
        density = -torch.log((high - low).to(torch.get_default_dtype()))
        return torch.where(inside, density, -math.inf)

    @override
    def relations(self, low: torch.Tensor, high: torch.Tensor) -> list[tuple[torch.Tensor, str]]:
        width = high.long() - low.long()
        return [
            ((low < high).all(), "`low` has to be lower than `high`"),
            # a negative width is an overflow of int64
            (((width >= 0) & (width <= 2**53)).all(), "`high - low` has to be at most 2**53"),
        ]
