r"""Contain the example generator of a multi-label classification
problem."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["MultiLabel"]

import math

import torch
from coola.random import make_torch_generator
from coola.validation import validate_finite, validate_ge, validate_int

from startorch import constants as ct
from startorch.core.field import Field
from startorch.example.tabular.base import FlatExampleGenerator

if TYPE_CHECKING:
    from startorch.core.stream import Stream


class MultiLabel(FlatExampleGenerator):
    r"""Implement an example generator of multi-label classification
    problems.

    The features are standard Normal values. Each example has
    ``num_labels`` labels, and the label ``k`` is 1 with the probability
    ``sigmoid(x @ weights[:, k] + bias[k])``. The generator creates the
    keys ``target``, of shape ``(*size, num_labels)`` with the values 0
    and 1, and ``feature``.

    The weights are Normal values of variance
    ``scale ** 2 / feature_size`` and the biases standard Normal values,
    drawn from ``seed`` at construction.

    Args:
        num_labels: The number of labels, at least 1.
        feature_size: The number of features, at least 1.
        scale: The scale of the weights, finite and non-negative. A
            larger value makes the labels easier to predict.
        seed: The seed of the weights and of the biases.

    Raises:
        TypeError: if a parameter has not the right type.
        ValueError: if a size is lower than 1 or ``scale`` is negative
            or not finite.

    Example usage:

    ```pycon

    >>> from startorch.example.tabular import MultiLabel
    >>> MultiLabel(num_labels=3, feature_size=4, seed=1).generate((10,))
    {'target': tensor([[...]]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(
        self,
        *,
        num_labels: int = 5,
        feature_size: int = 10,
        scale: float = 3.0,
        seed: int,
    ) -> None:
        super().__init__()
        for name, value in (("num_labels", num_labels), ("feature_size", feature_size)):
            validate_int(value, name=name)
            validate_ge(value, 1, name=name)
        validate_finite(scale, name="scale")
        validate_ge(scale, 0, name="scale")
        validate_int(seed, name="seed")
        self._num_labels = int(num_labels)
        self._feature_size = int(feature_size)
        self._scale = float(scale)
        self._seed = int(seed)
        generator = make_torch_generator(self._seed)
        self._weights = torch.randn(
            self._feature_size, self._num_labels, generator=generator, device="cpu"
        ) * (self._scale / math.sqrt(self._feature_size))
        self._bias = torch.randn(self._num_labels, generator=generator, device="cpu")
        self.spec = {
            ct.TARGET: Field("int", (self._num_labels,), time=False),
            ct.FEATURE: Field("float", (self._feature_size,), time=False),
        }

    def _generate_flat(
        self, num_examples: int, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        features = torch.randn(
            num_examples,
            self._feature_size,
            generator=stream.child("features").torch(device),
            device=device,
        )
        logits = features @ self._weights.to(features) + self._bias.to(features)
        uniform = torch.rand(
            num_examples,
            self._num_labels,
            generator=stream.child("target").torch(device),
            device=device,
        )
        return {ct.TARGET: (uniform < logits.sigmoid()).long(), ct.FEATURE: features}
