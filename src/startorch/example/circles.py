r"""Contain a example generators to generate binary classification data
where the data are generated with a large circle containing a smaller
circle in 2d."""

from __future__ import annotations

from typing import TYPE_CHECKING

from coola.validation import (
    validate_finite,
    validate_ge,
    validate_int,
    validate_isinstance,
    validate_range,
)

__all__ = ["CirclesClassification", "make_circles_classification"]

import math

import torch
from batchtensor.nested import shuffle_along_batch

from startorch import constants as ct
from startorch.example.base import ExampleGenerator
from startorch.example.utils import make_examples

if TYPE_CHECKING:
    from startorch.utils.typing import Size


class CirclesClassification(ExampleGenerator):
    r"""Implements a binary classification example generator where the
    data are generated with a large circle containing a smaller circle
    in 2d.

    The implementation is based on
    [`sklearn.datasets.make_circles`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_circles.html).

    Args:
        shuffle: If ``True``, the examples are shuffled.
        noise_std: The standard deviation of the Gaussian
            noise.
        factor: The scale factor between inner and outer
            circle in the range ``[0, 1)``.
        ratio: The ratio between the number of examples in
            outer circle and inner circle.

    Raises:
        TypeError: if one of the parameters is not valid.
        ValueError: if one of the parameters is not valid.

    Example usage:

    ```pycon

    >>> from startorch.example import CirclesClassification
    >>> generator = CirclesClassification()
    >>> generator
    CirclesClassification(
      (shuffle): True
      (noise_std): 0.0
      (factor): 0.8
      (ratio): 0.5
    )
    >>> batch = generator.generate((10,))
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(
        self,
        *,
        shuffle: bool = True,
        noise_std: float = 0.0,
        factor: float = 0.8,
        ratio: float = 0.5,
    ) -> None:
        super().__init__()
        validate_isinstance(shuffle, bool, name="shuffle")
        self._shuffle = shuffle
        validate_finite(noise_std, name="noise_std")
        validate_ge(noise_std, 0, name="noise_std")
        self._noise_std = float(noise_std)

        validate_range(factor, 0.0, 1.0, high_inclusive=False, name="factor")
        self._factor = float(factor)

        validate_range(ratio, 0.0, 1.0, high_inclusive=False, name="ratio")
        self._ratio = float(ratio)

    def generate(
        self, size: Size, *, rng: torch.Generator | None = None
    ) -> dict[str, torch.Tensor]:
        return make_examples(
            lambda num_examples: make_circles_classification(
                num_examples=num_examples,
                shuffle=self._shuffle,
                noise_std=self._noise_std,
                factor=self._factor,
                ratio=self._ratio,
                rng=rng,
            ),
            size,
        )


def make_circles_classification(
    *,
    num_examples: int = 100,
    shuffle: bool = True,
    noise_std: float = 0.0,
    factor: float = 0.8,
    ratio: float = 0.5,
    rng: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    r"""Generate a binary classification dataset where the data are
    generated with a large circle containing a smaller circle in 2d.

    The implementation is based on
    [`sklearn.datasets.make_circles`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_circles.html).

    Args:
        num_examples: The number of examples.
        shuffle: If ``True``, the examples are shuffled.
        noise_std: The standard deviation of the Gaussian
            noise.
        factor: The scale factor between inner and outer
            circle in the range ``[0, 1)``.
        ratio: The ratio between the number of examples in
            outer circle and inner circle.
        rng: An optional random generator.

    Returns:
        A dictionary with two items:
            - ``'input'``: a ``BatchedTensor`` of type float and
                shape ``(num_examples, 2)``. This
                tensor represents the input features.
            - ``'target'``: a ``BatchedTensor`` of type long and
                shape ``(num_examples,)``. This tensor represents
                the targets.

    Raises:
        ValueError: if one of the parameters is not valid.

    Example usage:

    ```pycon

    >>> from startorch.example import make_circles_classification
    >>> batch = make_circles_classification(num_examples=10)
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """
    validate_int(num_examples, name="num_examples")
    validate_ge(num_examples, 1, name="num_examples")
    validate_finite(noise_std, name="noise_std")
    validate_ge(noise_std, 0, name="noise_std")
    validate_range(factor, 0.0, 1.0, high_inclusive=False, name="factor")
    validate_range(ratio, 0.0, 1.0, high_inclusive=False, name="ratio")

    num_examples_out = math.ceil(num_examples * ratio)
    num_examples_in = num_examples - num_examples_out

    linspace_out = torch.linspace(0, 2 * math.pi, num_examples_out)
    linspace_in = torch.linspace(0, 2 * math.pi, num_examples_in)
    outer_circ = torch.stack([linspace_out.cos(), linspace_out.sin()], dim=1)
    inner_circ = torch.stack([linspace_in.cos() * factor, linspace_in.sin() * factor], dim=1)

    features = torch.cat([outer_circ, inner_circ], dim=0)
    targets = torch.cat(
        [
            torch.zeros(num_examples_out, dtype=torch.long),
            torch.ones(num_examples_in, dtype=torch.long),
        ],
        dim=0,
    )

    if noise_std > 0.0:
        features += noise_std * torch.randn(num_examples, 2, generator=rng)

    batch = {ct.TARGET: targets, ct.FEATURE: features}
    if shuffle:
        batch = shuffle_along_batch(batch, generator=rng)
    return batch
