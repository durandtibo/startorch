r"""Contain the example generator of a learning to rank problem."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["Ranking"]

import math

import torch
from coola.random import make_torch_generator
from coola.validation import validate_finite, validate_ge, validate_int

from startorch import constants as ct
from startorch.core.field import Field
from startorch.example.tabular.base import FlatExampleGenerator

if TYPE_CHECKING:
    from startorch.core.stream import Stream


class Ranking(FlatExampleGenerator):
    r"""Implement an example generator of learning to rank problems.

    An example is a query with ``num_items`` items. The generator
    creates the keys ``feature``, of shape
    ``(*size, num_items, feature_size)`` with standard Normal values, and
    ``target``, of shape ``(*size, num_items)``, the relevance of each item
    in ``[0, num_levels)``.

    The score of an item is ``x @ weights + noise_std * e``, with a unit
    vector ``weights`` drawn from ``seed`` at construction and a standard
    Normal ``e``. The relevance levels cut the distribution of the score
    in parts of the same probability.

    Args:
        num_items: The number of items of a query, at least 1.
        feature_size: The number of features of an item, at least 1.
        num_levels: The number of relevance levels, at least 2.
        noise_std: The standard deviation of the noise of the score,
            finite and non-negative.
        seed: The seed of the weights.

    Raises:
        TypeError: if a parameter has not the right type.
        ValueError: if a parameter is not in its range.

    Example usage:

    ```pycon

    >>> from startorch.example.tabular import Ranking
    >>> Ranking(num_items=4, feature_size=3, seed=1).generate((2,))
    {'target': tensor([[...]]), 'feature': tensor([[[...]]])}

    ```
    """

    def __init__(
        self,
        *,
        num_items: int = 10,
        feature_size: int = 5,
        num_levels: int = 5,
        noise_std: float = 0.1,
        seed: int,
    ) -> None:
        super().__init__()
        for name, value, low in (
            ("num_items", num_items, 1),
            ("feature_size", feature_size, 1),
            ("num_levels", num_levels, 2),
        ):
            validate_int(value, name=name)
            validate_ge(value, low, name=name)
        validate_finite(noise_std, name="noise_std")
        validate_ge(noise_std, 0, name="noise_std")
        validate_int(seed, name="seed")
        self._num_items = int(num_items)
        self._feature_size = int(feature_size)
        self._num_levels = int(num_levels)
        self._noise_std = float(noise_std)
        self._seed = int(seed)
        weights = torch.randn(
            self._feature_size, generator=make_torch_generator(self._seed), device="cpu"
        )
        self._weights = weights / weights.norm()
        self.spec = {
            ct.TARGET: Field("int", (self._num_items,), time=False),
            ct.FEATURE: Field("float", (self._num_items, self._feature_size), time=False),
        }

    def _generate_flat(
        self, num_examples: int, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        features = torch.randn(
            num_examples,
            self._num_items,
            self._feature_size,
            generator=stream.child("features").torch(device),
            device=device,
        )
        noise = torch.randn(
            num_examples,
            self._num_items,
            generator=stream.child("noise").torch(device),
            device=device,
        )
        score = features @ self._weights.to(features) + self._noise_std * noise
        # the probability of a lower score
        rank = torch.special.ndtr(score / math.hypot(1.0, self._noise_std))
        target = (rank * self._num_levels).long().clamp(max=self._num_levels - 1)
        return {ct.TARGET: target, ct.FEATURE: features}
