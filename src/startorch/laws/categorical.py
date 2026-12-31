r"""Contain the laws of categories."""

from __future__ import annotations

__all__ = ["Bernoulli", "Categorical", "Permutation"]

from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_ge, validate_int
from typing_extensions import override

from startorch.core.law import Law
from startorch.core.var import Var
from startorch.utils.domain import PROBABILITY, Domain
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
        return probabilities.gather(-1, value.unsqueeze(-1)).squeeze(-1).log()

    @override
    def relations(self, weights: torch.Tensor) -> list[tuple[torch.Tensor, str]]:
        return [((weights.sum(dim=-1) > 0).all(), "`weights` has to have a positive sum")]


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
        return law.log_prob(value.to(prob.dtype))


class Permutation(Law):
    r"""Implement the uniform law on the permutation matrices.

    Each value is a matrix of shape ``(size, size)`` with one 1 in each
    row and each column.

    Args:
        size: The number of rows, at least 1.
        shape: The event shape, before the matrix.
        time: If ``True``, the values have a time axis, with one
            draw for each step.

    Raises:
        TypeError: if ``size`` is not an integer.
        ValueError: if ``size`` is lower than 1.

    Example usage:

    ```pycon

    >>> from startorch.laws import Permutation
    >>> Permutation(size=3).sample(2, rng=1).sum(dim=1)
    tensor([[1., 1., 1.],
            [1., 1., 1.]])

    ```
    """

    domains: ClassVar[dict[str, Domain]] = {}

    def __init__(
        self, size: int, *, shape: tuple[int, ...] | None = None, time: bool = False
    ) -> None:
        validate_int(size, name="size")
        validate_ge(size, 1, name="size")
        self._size = int(size)
        super().__init__(shape=shape, time=time)

    @override
    def core_shape(self, variables: Mapping[str, Var]) -> tuple[int, ...]:
        return (self._size, self._size)

    @override
    def noise(
        self, shape: tuple[int, ...], *, generator: torch.Generator, device: torch.device
    ) -> torch.Tensor:
        # one value for each row
        return torch.rand(shape[:-1], generator=generator, device=device)

    @override
    def transform(self, noise: torch.Tensor) -> torch.Tensor:
        eye = torch.eye(self._size, device=noise.device)
        return eye[noise.argsort(dim=-1)]
