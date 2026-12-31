r"""Contain the example generator of a checkerboard classification
problem."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["CheckerboardClassification"]

import torch
from coola.validation import validate_ge, validate_int

from startorch import constants as ct
from startorch.core.field import Field
from startorch.example.tabular.base import FlatExampleGenerator
from startorch.utils.tensor import add_gaussian_noise
from startorch.utils.validation import validate_noise_std

if TYPE_CHECKING:
    from startorch.core.stream import Stream


class CheckerboardClassification(FlatExampleGenerator):
    r"""Implement a binary classification example generator where the
    classes are the two colors of a checkerboard in 2d.

    The points are uniform in ``[0, num_squares)`` in each of the two
    dimensions, and the class of a point in the square ``(i, j)`` is
    ``(i + j) % 2``. The Gaussian noise is added to the features after
    the classes are chosen.

    Args:
        num_squares: The number of squares of a side, at least 2.
        noise_std: The standard deviation of the Gaussian noise.

    Raises:
        TypeError: if a parameter has not the right type.
        ValueError: if ``num_squares`` is lower than 2 or ``noise_std``
            is negative or not finite.

    Example usage:

    ```pycon

    >>> from startorch.example.tabular import CheckerboardClassification
    >>> generator = CheckerboardClassification()
    >>> generator
    CheckerboardClassification(num_squares=4, noise_std=0.0)
    >>> generator.generate((10,))
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(self, *, num_squares: int = 4, noise_std: float = 0.0) -> None:
        super().__init__()
        validate_int(num_squares, name="num_squares")
        validate_ge(num_squares, 2, name="num_squares")
        self._num_squares = int(num_squares)
        self._noise_std = validate_noise_std(noise_std)
        self.spec = {
            ct.TARGET: Field("int", (), time=False),
            ct.FEATURE: Field("float", (2,), time=False),
        }

    def _generate_flat(
        self, num_examples: int, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        features = self._num_squares * torch.rand(
            num_examples, 2, generator=stream.child("features").torch(device), device=device
        )
        target = features.long().sum(dim=1) % 2
        features = add_gaussian_noise(
            features, self._noise_std, rng=stream.child("noise").torch(device)
        )
        return {ct.TARGET: target, ct.FEATURE: features}
