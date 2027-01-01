r"""Contain the multinomial law."""

from __future__ import annotations

__all__ = ["Multinomial"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import RejectionLaw
from startorch.laws.samplers import binomial
from startorch.utils.domain import NON_NEGATIVE_INTEGER, Domain
from startorch.utils.mixture import rescale_weights

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys
    from startorch.core.var import Kind, Var

    Parameter = Expr | str | float | torch.Tensor | list | dict


class Multinomial(RejectionLaw):
    r"""Implement the multinomial law: the number of trials that give each
    category. The values have one more dimension, the categories.

    Args:
        num_trials: The number of trials, an integer of at least 0.
        weights: The weight of each category, non-negative with a
            positive sum, along the last dimension, whose length is the
            number of categories.
        shape: The event shape. ``None`` means the shape of the
            parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if ``weights`` has no category, or a constant parameter is not
            in its domain.

    Example usage:

    ```pycon

    >>> from startorch.laws import Multinomial
    >>> Multinomial(10, [1.0, 1.0, 2.0]).sample(3, rng=1).sum(dim=1)
    tensor([10, 10, 10])

    ```
    """

    kind: ClassVar[Kind] = "int"
    domains: ClassVar[dict[str, Domain]] = {
        "num_trials": NON_NEGATIVE_INTEGER,
        "weights": Domain(low=0.0),
    }
    core_ndim: ClassVar[dict[str, int]] = {"weights": 1}

    def __init__(
        self,
        num_trials: Parameter,
        weights: Parameter,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, num_trials=num_trials, weights=weights)

    @override
    def core_shape(self, variables: Mapping[str, Var]) -> tuple[int, ...]:
        size = variables["weights"].shape[-1]
        if size < 1:
            msg = "`weights` has to have at least 1 category"
            raise ValueError(msg)
        return (size,)

    @override
    def draw(
        self,
        shape: tuple[int, ...],
        parameters: list[torch.Tensor],
        *,
        keys: Keys,
    ) -> torch.Tensor:
        num_trials, weights = parameters
        weights = rescale_weights(weights)
        # the sum of the weights of each category and of the next ones
        tails = weights.flip(-1).cumsum(dim=-1).flip(-1)
        # a parameter has the shape of the values without the categories
        left = num_trials.broadcast_to(shape[:-1])
        counts = []
        for i in range(shape[-1] - 1):
            prob = (weights[..., i] / tails[..., i]).nan_to_num(0.0).clamp(0.0, 1.0)
            count = binomial(left.contiguous(), prob.contiguous(), keys.fork(str(i)))
            counts.append(count)
            left = left - count
        counts.append(left.long())
        return torch.stack(counts, dim=-1)

    @override
    def log_prob(
        self, value: torch.Tensor, num_trials: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        weights = rescale_weights(weights)
        probabilities = weights / weights.sum(dim=-1, keepdim=True)
        count = value.to(probabilities.dtype)
        inside = (count >= 0).all(dim=-1) & (count.sum(dim=-1) == num_trials)
        count = count.clamp_min(0)
        density = (
            torch.lgamma(num_trials + 1)
            - torch.lgamma(count + 1).sum(dim=-1)
            + torch.xlogy(count, probabilities).sum(dim=-1)
        )
        return density.where(inside, -torch.inf)

    @override
    def relations(
        self, num_trials: torch.Tensor, weights: torch.Tensor
    ) -> list[tuple[torch.Tensor, str]]:
        del num_trials  # the condition is on the weights
        return [((weights.sum(dim=-1) > 0).all(), "`weights` has to have a positive sum")]
