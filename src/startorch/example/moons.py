r"""Contain an example generator to generate binary classification data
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

__all__ = ["MoonsClassification", "make_moons_classification"]

import math

import torch
from batchtensor.nested import shuffle_along_batch

from startorch import constants as ct
from startorch.example.base import ExampleGenerator
from startorch.example.utils import make_examples

if TYPE_CHECKING:
    from startorch.utils.typing import Size


class MoonsClassification(ExampleGenerator):
    r"""Implements a binary classification example generator where the
    data are generated with a large circle containing a smaller circle
    in 2d.

    The implementation is based on
    [`sklearn.datasets.make_moons`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_moons.html).

    Args:
        shuffle: If ``True``, the examples are shuffled.
        noise_std: The standard deviation of the Gaussian
            noise.
        ratio: The ratio between the number of examples in
            outer circle and inner circle.

    Raises:
        TypeError: if one of the parameters has an invalid type.
        ValueError: if one of the parameters has an invalid value.

    Example usage:

    ```pycon

    >>> from startorch.example import MoonsClassification
    >>> generator = MoonsClassification()
    >>> generator
    MoonsClassification(
      (shuffle): True
      (noise_std): 0.0
      (ratio): 0.5
    )
    >>> batch = generator.generate((10,))
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(self, *, shuffle: bool = True, noise_std: float = 0.0, ratio: float = 0.5) -> None:
        super().__init__()
        validate_isinstance(shuffle, bool, name="shuffle")
        self._shuffle = shuffle
        validate_finite(noise_std, name="noise_std")
        validate_ge(noise_std, 0, name="noise_std")
        self._noise_std = float(noise_std)

        validate_range(ratio, 0.0, 1.0, high_inclusive=False, name="ratio")
        self._ratio = float(ratio)

    def generate(
        self, size: Size, *, rng: torch.Generator | None = None
    ) -> dict[str, torch.Tensor]:
        return make_examples(
            lambda num_examples: make_moons_classification(
                num_examples=num_examples,
                shuffle=self._shuffle,
                noise_std=self._noise_std,
                ratio=self._ratio,
                rng=rng,
            ),
            size,
        )


def make_moons_classification(
    *,
    num_examples: int = 100,
    shuffle: bool = True,
    noise_std: float = 0.0,
    ratio: float = 0.5,
    rng: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    r"""Generate a binary classification dataset where the data are two
    interleaving half circles in 2d.

    The implementation is based on
    [`sklearn.datasets.make_moons`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_moons.html).

    Args:
        num_examples: The number of examples.
        shuffle: If ``True``, the examples are shuffled.
        noise_std: The standard deviation of the Gaussian
            noise.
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

    >>> from startorch.example import make_moons_classification
    >>> batch = make_moons_classification(num_examples=10)
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """
    validate_int(num_examples, name="num_examples")
    validate_ge(num_examples, 1, name="num_examples")
    validate_finite(noise_std, name="noise_std")
    validate_ge(noise_std, 0, name="noise_std")
    validate_range(ratio, 0.0, 1.0, high_inclusive=False, name="ratio")

    num_examples_out = math.ceil(num_examples * ratio)
    num_examples_in = num_examples - num_examples_out

    linspace_out = torch.linspace(0, math.pi, num_examples_out)
    linspace_in = torch.linspace(0, math.pi, num_examples_in)
    outer_circ = torch.stack([linspace_out.cos(), linspace_out.sin()], dim=1)
    inner_circ = torch.stack([1.0 - linspace_in.cos(), 0.5 - linspace_in.sin()], dim=1)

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
