r"""Contain an example generator to generate binary classification data
where the data are generated with a large circle containing a smaller
circle in 2d."""

from __future__ import annotations

from coola.validation import (
    validate_finite,
    validate_ge,
    validate_isinstance,
    validate_range,
)

from startorch.utils.seed import get_generator_device
from startorch.utils.tensor import shuffle_batch

__all__ = ["MoonsClassification"]

import math

import torch

from startorch import constants as ct
from startorch.example.base import FlatExampleGenerator


class MoonsClassification(FlatExampleGenerator):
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

    def _generate(
        self, num_examples: int, *, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        device = get_generator_device(rng)
        num_examples_out = math.ceil(num_examples * self._ratio)
        num_examples_in = num_examples - num_examples_out

        linspace_out = torch.linspace(0, math.pi, num_examples_out, device=device)
        linspace_in = torch.linspace(0, math.pi, num_examples_in, device=device)
        outer_circ = torch.stack([linspace_out.cos(), linspace_out.sin()], dim=1)
        inner_circ = torch.stack([1.0 - linspace_in.cos(), 0.5 - linspace_in.sin()], dim=1)

        features = torch.cat([outer_circ, inner_circ], dim=0)
        targets = torch.cat(
            [
                torch.zeros(num_examples_out, dtype=torch.long, device=device),
                torch.ones(num_examples_in, dtype=torch.long, device=device),
            ],
            dim=0,
        )

        if self._noise_std > 0.0:
            features += self._noise_std * torch.randn(num_examples, 2, generator=rng, device=device)

        batch = {ct.TARGET: targets, ct.FEATURE: features}
        if self._shuffle:
            batch = shuffle_batch(batch, rng=rng)
        return batch
