r"""Contain the tensor generators of the Bernoulli family."""

from __future__ import annotations

__all__ = ["Bernoulli", "Binomial"]

from typing import TYPE_CHECKING

from startorch.random import bernoulli, binomial
from startorch.tensor.base import (
    TensorGenerator,
    resolve_int,
    resolve_probability,
    sample_float,
)

if TYPE_CHECKING:
    import torch

    from startorch.utils.typing import Size


class Bernoulli(TensorGenerator):
    r"""Implement a tensor generator that samples values from a
    Bernoulli distribution.

    The values are 0 and 1 with the default floating data type.

    Args:
        prob: The probability of 1, in ``[0, 1]``. It is a number, a
            tensor generator or the configuration of a tensor generator.

    Raises:
        ValueError: if ``prob`` is not in ``[0, 1]``.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Bernoulli
    >>> generator = Bernoulli(prob=0.2)
    >>> generator
    Bernoulli(prob=0.2)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(self, prob: TensorGenerator | dict | float = 0.5) -> None:
        super().__init__()
        self._prob = resolve_probability(prob, "prob")

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        return bernoulli(sample_float(self._prob, size, rng), rng=rng)


class Binomial(TensorGenerator):
    r"""Implement a tensor generator that samples values from a Binomial
    distribution: the number of successes of independent trials.

    The values are integers with the default floating data type. Each
    parameter is a number, a tensor generator or the configuration of a
    tensor generator.

    Args:
        num_trials: The number of trials, a non-negative integer.
        prob: The probability of success of a trial, in ``[0, 1]``.

    Raises:
        ValueError: if ``num_trials`` is not a non-negative integer or
            ``prob`` is not in ``[0, 1]``.

    Example usage:

    ```pycon

    >>> from startorch.tensor import Binomial
    >>> generator = Binomial(num_trials=10, prob=0.2)
    >>> generator
    Binomial(num_trials=10, prob=0.2)
    >>> generator.generate((2, 6))
    tensor([[...]])

    ```
    """

    def __init__(
        self,
        num_trials: TensorGenerator | dict | float = 1,
        prob: TensorGenerator | dict | float = 0.5,
    ) -> None:
        super().__init__()
        self._num_trials = resolve_int(num_trials, "num_trials", low=0)
        self._prob = resolve_probability(prob, "prob")

    def _generate(self, size: Size, *, rng: torch.Generator | None) -> torch.Tensor:
        num_trials = sample_float(self._num_trials, size, rng)
        prob = sample_float(self._prob, size, rng)
        return binomial(num_trials, prob, rng=rng)
