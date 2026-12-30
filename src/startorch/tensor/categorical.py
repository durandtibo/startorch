r"""Contain the implementation of tensor generators where the values are
sampled from a categorical distribution."""

from __future__ import annotations

from coola.utils.tensor import to_tensor
from coola.validation import validate_finite, validate_ge, validate_int

__all__ = ["Multinomial"]

import math
from typing import TYPE_CHECKING

import torch

from startorch.tensor.base import TensorGenerator
from startorch.utils.seed import get_generator_device
from startorch.utils.validation import validate_all_finite

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.utils.typing import Size


class Multinomial(TensorGenerator):
    r"""Implement a class to generate tensors of categorical variables
    where each value is sampled from a multinomial distribution.

    Args:
        weights: The vector of weights associated at each
            category. It must be a float tensor of shape
            ``(num_categories,)``. The weights have to be positive but
            do not need to sum to 1.

    Raises:
        ValueError: if the weights are not a 1D tensor of finite
            positive values with a positive sum.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.tensor import Multinomial
    >>> generator = Multinomial(torch.ones(10))
    >>> generator
    Multinomial(
      (weights): tensor([1., 1., 1., 1., 1., 1., 1., 1., 1., 1.])
    )
    >>> generator.generate(size=(4, 12))
    tensor([[...]])

    ```
    """

    def __init__(self, weights: torch.Tensor | Sequence[float]) -> None:
        super().__init__()
        self._weights = to_tensor(weights).clone()
        self._probabilities = _prepare_probabilities(self._weights)

    def generate(self, size: Size, *, rng: torch.Generator | None = None) -> torch.Tensor:
        if math.prod(size) == 0:
            return torch.empty(size, dtype=torch.long, device=get_generator_device(rng))
        probabilities = self._probabilities.to(get_generator_device(rng) or "cpu")
        return torch.multinomial(
            probabilities, math.prod(size), replacement=True, generator=rng
        ).view(*size)

    @classmethod
    def make_uniform_weights(cls, num_categories: int) -> Multinomial:
        r"""Instantiate the weights with a uniform pattern.

        All the categories have the same probability.
        The weight of the ``i``-th category (``w_i``) is generated
        with the rule: ``w_i = 1``

        Args:
            num_categories: The number of categories.

        Returns:
            A tensor generator where the weights of the multinomial
                distribution follow a uniform pattern.

        Raises:
            ValueError: if ``num_categories`` is lower than 1.

        Example usage:

        ```pycon
        >>> import torch
        >>> from startorch.tensor import Multinomial
        >>> generator = Multinomial.make_uniform_weights(10)
        >>> generator
        Multinomial(
          (weights): tensor([1., 1., 1., 1., 1., 1., 1., 1., 1., 1.])
        )
        >>> generator.generate(size=(4, 12))
        tensor([[...]])

        ```
        """
        validate_int(num_categories, name="num_categories")
        validate_ge(num_categories, 1, name="num_categories")
        return cls(weights=torch.ones(num_categories))

    @classmethod
    def make_linear_weights(
        cls,
        num_categories: int,
    ) -> Multinomial:
        r"""Instantiate the weights with a linear pattern.

        The weight of the ``i``-th category (``w_i``) is generated
        with the rule: ``w_i = num_categories - i``

        Args:
            num_categories: The number of categories.

        Returns:
            A tensor generator where the weights of the multinomial
                distribution follow a linear pattern.

        Raises:
            ValueError: if ``num_categories`` is lower than 1.

        Example usage:

        ```pycon
        >>> import torch
        >>> from startorch.tensor import Multinomial
        >>> generator = Multinomial.make_linear_weights(10)
        >>> generator
        Multinomial(
          (weights): tensor([10.,  9.,  8.,  7.,  6.,  5.,  4.,  3.,  2.,  1.])
        )
        >>> generator.generate(size=(4, 12))
        tensor([[...]])

        ```
        """
        validate_int(num_categories, name="num_categories")
        validate_ge(num_categories, 1, name="num_categories")
        return cls(
            weights=num_categories * torch.ones(num_categories) - torch.arange(num_categories)
        )

    @classmethod
    def make_exp_weights(cls, num_categories: int, scale: float = 0.1) -> Multinomial:
        r"""Instantiate the weights with an exponential pattern.

        The weight of the ``i``-th category (``w_i``) is generated with
        the rule: ``w_i = exp(-scale * i)``

        Args:
            num_categories: The number of categories.
            scale: The scale parameter that controls the
                exponential function.

        Returns:
            A tensor generator where the weights of the multinomial
                distribution follow an exponential pattern.

        Raises:
            ValueError: if ``num_categories`` is lower than 1 or
                ``scale`` is not finite.

        Example usage:

        ```pycon
        >>> import torch
        >>> from startorch.tensor import Multinomial
        >>> generator = Multinomial.make_exp_weights(10)
        >>> generator
        Multinomial(
          (weights): tensor([1.0000, 0.9048, 0.8187, 0.7408, 0.6703, 0.6065, 0.5488, 0.4966, 0.4493,
                    0.4066])
        )
        >>> generator.generate(size=(4, 12))
        tensor([[...]])

        ```
        """
        validate_int(num_categories, name="num_categories")
        validate_ge(num_categories, 1, name="num_categories")
        validate_finite(scale, name="scale")
        return cls(weights=torch.arange(num_categories).float().mul(-scale).exp())


def _prepare_probabilities(weights: torch.Tensor | Sequence[float]) -> torch.Tensor:
    r"""Convert un-normalized positive weights to probabilities.

    Args:
        weights: The vector of weights associated to each
            category. The weights have to be positive. It must be a
            float tensor of shape ``(num_categories,)`` or a
            ``Sequence``.

    Returns:
        The vector of probability associated at each category.
            The output is a ``torch.Tensor`` of type float and
            shape ``(num_categories,)``

    Raises:
        ValueError: if the weights are not valid.

    Example usage:

    ```pycon

    >>> from startorch.tensor.categorical import _prepare_probabilities
    >>> _prepare_probabilities([1, 1, 1, 1])
    tensor([0.2500, 0.2500, 0.2500, 0.2500])

    ```
    """
    weights = to_tensor(weights)
    if weights.ndim != 1:
        msg = f"weights has to be a 1D tensor (received a {weights.ndim}D tensor)"
        raise ValueError(msg)
    validate_all_finite(weights, "weights")
    if weights.min() < 0:
        msg = (
            f"The values in weights have to be positive (min: {weights.min()}  weights: {weights})"
        )
        raise ValueError(msg)
    if weights.sum() == 0:
        msg = (
            f"The sum of the weights has to be greater than 0 (sum: {weights.sum()}  "
            f"weights: {weights})"
        )
        raise ValueError(msg)
    return weights.float() / weights.sum()
