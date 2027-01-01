r"""Contain the Categorical law."""

from __future__ import annotations

__all__ = ["Categorical"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import Law
from startorch.core.var import Var
from startorch.utils.domain import Domain
from startorch.utils.mixture import rescale_weights

if TYPE_CHECKING:
    from collections.abc import Mapping

    from startorch.core.expr import Expr
    from startorch.core.var import Kind


class Categorical(Law):
    r"""Implement the categorical law: the values are categories, integers
    in ``[0, num_categories)``.

    Args:
        weights: The weight of each category, non-negative with a
            positive sum, along the last dimension, whose length is the
            number of categories. The probability of a category is its
            weight divided by the sum.
        shape: The event shape. ``None`` means the shape of ``weights``
            without its last dimension.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if ``weights`` does not give an expression.
        ValueError: if ``weights`` has no dimension or no category, or
            constant weights are not finite, non-negative and with a
            positive sum.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.laws import Categorical
    >>> Categorical(torch.tensor([0.0, 0.0, 1.0])).sample(4)
    tensor([2, 2, 2, 2])

    ```
    """

    kind: ClassVar[Kind] = "int"
    domains: ClassVar[dict[str, Domain]] = {"weights": Domain(low=0.0)}
    core_ndim: ClassVar[dict[str, int]] = {"weights": 1}

    def __init__(
        self,
        weights: Expr | str | torch.Tensor | dict,
        *,
        shape: tuple[int, ...] | None = None,
        time: bool = False,
    ) -> None:
        super().__init__(shape=shape, time=time, weights=weights)

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        var = super().infer(variables)
        categories = variables["weights"].shape[-1]
        if categories < 1:
            msg = "`weights` has to have at least 1 category"
            raise ValueError(msg)
        return Var("int", var.shape, var.time, categories=categories)

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        return torch.rand(shape, generator=generator, device=device)

    @override
    def transform(self, noise: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        cdf = rescale_weights(weights).cumsum(dim=-1)
        cdf = (cdf / cdf[..., -1:]).contiguous()
        # the first category whose cumulative probability is greater than the noise
        return torch.searchsorted(cdf, noise.unsqueeze(-1).contiguous(), right=True).squeeze(-1)

    @override
    def log_prob(self, value: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        weights = rescale_weights(weights)
        probabilities = weights / weights.sum(dim=-1, keepdim=True)
        categories = probabilities.shape[-1]
        inside = (value >= 0) & (value < categories)
        index = value.clamp(0, categories - 1).unsqueeze(-1)
        return probabilities.gather(-1, index).squeeze(-1).log().where(inside, -torch.inf)

    @override
    def relations(self, weights: torch.Tensor) -> list[tuple[torch.Tensor, str]]:
        return [((weights.sum(dim=-1) > 0).all(), "`weights` has to have a positive sum")]
