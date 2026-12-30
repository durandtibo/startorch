r"""Contain an example generator to generate manifold data using the
Swiss roll pattern."""

from __future__ import annotations

from coola.validation import validate_finite, validate_ge, validate_isinstance

from startorch.utils.seed import get_generator_device

__all__ = ["SwissRoll"]

import math

import torch

from startorch import constants as ct
from startorch.example.base import FlatExampleGenerator


class SwissRoll(FlatExampleGenerator):
    r"""Implements a manifold example generator based on the Swiss roll
    pattern.

    The implementation is based on
    [`sklearn.datasets.make_swiss_roll`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_swiss_roll.html).

    Args:
        noise_std: The standard deviation of the Gaussian noise.
        spin: The number of spins of the Swiss roll.
        hole: If ``True`` generates the Swiss roll with a hole.

    Raises:
        ValueError: if one of the parameters is not valid.

    Example usage:

    ```pycon

    >>> from startorch.example import SwissRoll
    >>> generator = SwissRoll()
    >>> generator
    SwissRoll(
      (noise_std): 0.0
      (spin): 1.5
      (hole): False
    )
    >>> batch = generator.generate((10,))
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(
        self,
        *,
        noise_std: float = 0.0,
        spin: float = 1.5,
        hole: bool = False,
    ) -> None:
        super().__init__()
        validate_finite(noise_std, name="noise_std")
        validate_ge(noise_std, 0, name="noise_std")
        self._noise_std = float(noise_std)

        validate_finite(spin, name="spin")
        validate_ge(spin, 1e-10, name="spin")
        self._spin = float(spin)
        validate_isinstance(hole, bool, name="hole")
        self._hole = hole

    def _generate(
        self, num_examples: int, *, rng: torch.Generator | None
    ) -> dict[str, torch.Tensor]:
        device = get_generator_device(rng)
        if self._hole:
            corners = torch.tensor(
                [
                    [math.pi * (1.5 + i), j * 7]
                    for i in range(3)
                    for j in range(3)
                    if (i != 1 or j != 1)
                ],
                device=device,
            )
            # ``multinomial`` does not draw 0 samples.
            corner_index = (
                torch.multinomial(
                    torch.ones(8, device=device),
                    num_examples,
                    replacement=True,
                    generator=rng,
                )
                if num_examples
                else torch.empty(0, dtype=torch.long, device=device)
            )
            parameters = torch.rand(num_examples, 2, generator=rng, device=device) * torch.tensor(
                [[math.pi, 7.0]], device=device
            )
            values = corners[corner_index] + parameters
            targets, y = values[:, 0:1], values[:, 1:2]
        else:
            targets = (
                torch.rand(num_examples, 1, generator=rng, device=device)
                .mul(2.0)
                .add(1.0)
                .mul(self._spin * math.pi)
            )
            y = torch.rand(num_examples, 1, generator=rng, device=device).mul(21.0)

        x = targets.cos().mul(targets)
        z = targets.sin().mul(targets)

        features = torch.cat((x, y, z), dim=1)
        if self._noise_std > 0.0:
            features += self._noise_std * torch.randn(num_examples, 3, generator=rng, device=device)
        return {ct.TARGET: targets.flatten(), ct.FEATURE: features}
