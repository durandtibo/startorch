r"""Contain the laws of the rankings.

A ranking is a vector of the ``size`` items ``0, ..., size - 1``, from
the first to the last.
"""

from __future__ import annotations

__all__ = ["Mallows", "PlackettLuce"]

from typing import TYPE_CHECKING, ClassVar

import torch
from typing_extensions import override

from startorch.core.law import Law
from startorch.core.var import Var
from startorch.utils.domain import NON_NEGATIVE_INTEGER, POSITIVE, Domain

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.expr import Expr
    from startorch.core.keys import Keys
    from startorch.core.var import Kind

    Parameter = Expr | str | float | torch.Tensor | list | dict


class PlackettLuce(Law):
    r"""Implement the Plackett-Luce law of the rankings.

    The items are drawn one by one without replacement, each with a
    probability proportional to its weight among the remaining ones.

    Args:
        weights: The weight of each item, greater than 0, along the last
            dimension, whose length is the number of items.
        shape: The event shape, before the ranking. ``None`` means the
            shape of ``weights`` without its last dimension.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if ``weights`` does not give an expression.
        ValueError: if ``weights`` has no dimension or no item, or
            constant weights are not greater than 0.

    Example usage:

    ```pycon

    >>> from startorch.laws import PlackettLuce
    >>> PlackettLuce([1e6, 1.0, 1e-6]).sample(2, rng=1)
    tensor([[0, 1, 2],
            [0, 1, 2]])

    ```
    """

    kind: ClassVar[Kind] = "int"
    domains: ClassVar[dict[str, Domain]] = {"weights": POSITIVE}
    core_ndim: ClassVar[dict[str, int]] = {"weights": 1}

    noise_kind = "uniform"

    def __init__(
        self,
        weights: Parameter,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, weights=weights)

    @override
    def core_shape(self, variables: Mapping[str, Var]) -> tuple[int, ...]:
        return variables["weights"].shape[-1:]

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        return _ranking_var(super().infer(variables), "weights")

    @override
    def noise(self, shape: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        return keys.uniform(shape)

    @override
    def transform(self, noise: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        # the order of the logarithms of the weights with a Gumbel noise
        gumbel = -(-noise.clamp(min=torch.finfo(noise.dtype).tiny).log()).log()
        return (weights.log() + gumbel).argsort(dim=-1, descending=True)

    @override
    def log_prob(self, value: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        inside = _is_ranking(value)
        index = torch.where(
            inside.unsqueeze(-1), value, torch.arange(value.shape[-1], device=value.device)
        )
        logits = weights.log().gather(-1, index)
        # the logarithm of the sum of the weights of the remaining items
        remaining = logits.flip(-1).logcumsumexp(dim=-1).flip(-1)
        return (logits - remaining).sum(dim=-1).where(inside, -torch.inf)


class Mallows(Law):
    r"""Implement the Mallows law of the rankings.

    The probability of a ranking is proportional to
    ``exp(-dispersion * distance)``, where the distance is the number of
    pairs of items whose order differs from the one of ``center``, the
    distance of Kendall.

    Args:
        center: The most probable ranking, along the last dimension.
        dispersion: The concentration around ``center``, at least 0.
            0 gives the uniform law.
        shape: The event shape, before the ranking. ``None`` means the
            shape of the parameters.
        axes: The axes of the values, see ``Law``.

    Raises:
        TypeError: if a parameter does not give an expression.
        ValueError: if ``center`` has no item, a constant ``center`` is
            not a ranking or a constant ``dispersion`` is negative.

    Example usage:

    ```pycon

    >>> from startorch.laws import Mallows
    >>> Mallows(center=[2, 0, 1], dispersion=100.0).sample(2, rng=1)
    tensor([[2, 0, 1],
            [2, 0, 1]])

    ```
    """

    kind: ClassVar[Kind] = "int"
    domains: ClassVar[dict[str, Domain]] = {
        "center": NON_NEGATIVE_INTEGER,
        "dispersion": Domain(low=0.0),
    }
    core_ndim: ClassVar[dict[str, int]] = {"center": 1}

    noise_kind = "uniform"

    def __init__(
        self,
        center: Parameter,
        dispersion: Parameter = 1.0,
        *,
        shape: tuple[int, ...] | None = None,
        axes: str | Sequence[str] = (),
    ) -> None:
        super().__init__(shape=shape, axes=axes, center=center, dispersion=dispersion)

    @override
    def core_shape(self, variables: Mapping[str, Var]) -> tuple[int, ...]:
        return variables["center"].shape[-1:]

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        return _ranking_var(super().infer(variables), "center")

    @override
    def noise(self, shape: tuple[int, ...], *, keys: Keys) -> torch.Tensor:
        return keys.uniform(shape)

    @override
    def transform(
        self, noise: torch.Tensor, center: torch.Tensor, dispersion: torch.Tensor
    ) -> torch.Tensor:
        # repeated insertion: the item i of the center is inserted before v of the i
        # previous items with a probability proportional to exp(-dispersion * v)
        size = noise.shape[-1]
        counts = torch.arange(1, size + 1, device=noise.device)
        rate = dispersion.unsqueeze(-1).to(noise.dtype)
        # the inverse of the distribution function of this truncated geometric law
        tail = -torch.expm1(-rate * counts)
        before = torch.where(
            rate > 0,
            -torch.log1p(-noise * tail) / rate.clamp(min=torch.finfo(noise.dtype).tiny),
            noise * counts,
        )
        before = torch.minimum(before.floor().long(), counts - 1)
        positions = counts - 1 - before
        for i in range(1, size):
            positions[..., :i] += positions[..., :i] >= positions[..., i : i + 1]
        center = center.long().expand(positions.shape)
        return torch.empty_like(center).scatter_(-1, positions, center)

    @override
    def log_prob(
        self, value: torch.Tensor, center: torch.Tensor, dispersion: torch.Tensor
    ) -> torch.Tensor:
        size = value.shape[-1]
        inside = _is_ranking(value)
        items = torch.arange(size, device=value.device)
        index = torch.where(inside.unsqueeze(-1), value, items)
        # the rank in the center of each item of the value
        ranks = center.long().expand(index.shape).argsort(dim=-1).gather(-1, index)
        discordant = ranks.unsqueeze(-1) > ranks.unsqueeze(-2)
        distance = discordant.triu(1).sum(dim=(-2, -1))
        # the normalizer is the product over i of the sum of exp(-dispersion * v), v < i
        terms = -dispersion[..., None, None] * items
        lower = torch.ones(size, size, dtype=torch.bool, device=value.device).tril()
        normalizer = terms.expand(*dispersion.shape, size, size).masked_fill(~lower, -torch.inf)
        density = -dispersion * distance - normalizer.logsumexp(dim=-1).sum(dim=-1)
        return density.where(inside, -torch.inf)

    @override
    def relations(
        self, center: torch.Tensor, dispersion: torch.Tensor
    ) -> list[tuple[torch.Tensor, str]]:
        del dispersion  # no condition
        return [(_is_ranking(center).all(), "`center` has to be a ranking of the items")]


def _is_ranking(value: torch.Tensor) -> torch.Tensor:
    r"""Indicate if vectors contain each item once.

    Args:
        value: The vectors, of shape ``(..., size)``.

    Returns:
        A boolean tensor of shape ``(...)``.
    """
    items = torch.arange(value.shape[-1], device=value.device)
    return (value.sort(dim=-1).values == items).all(dim=-1)


def _ranking_var(var: Var, name: str) -> Var:
    r"""Describe the values of a law of rankings.

    Args:
        var: The description without the number of categories, whose
            last dimension is the one of the items.
        name: The name of the parameter that gives the items.

    Returns:
        The description.

    Raises:
        ValueError: if there is no item.
    """
    size = var.shape[-1]
    if size < 1:
        msg = f"`{name}` has to have at least 1 item"
        raise ValueError(msg)
    return Var("int", var.shape, var.axes, categories=size)
