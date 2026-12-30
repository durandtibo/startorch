r"""Contain an example generator to generate manifold data using the
Swiss roll pattern."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["SwissRoll", "make_swiss_roll"]

import math

import torch

from startorch import constants as ct
from startorch.example.base import ExampleGenerator
from startorch.example.utils import make_examples
from startorch.utils.validation import check_interval, check_num_examples, check_std

if TYPE_CHECKING:
    from startorch.utils.typing import Size


class SwissRoll(ExampleGenerator):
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
        check_std(noise_std, "noise_std")
        self._noise_std = float(noise_std)

        check_interval(spin, low=1e-10, high=math.inf, name="spin")
        self._spin = float(spin)
        self._hole = bool(hole)

    def generate(
        self, size: Size, *, rng: torch.Generator | None = None
    ) -> dict[str, torch.Tensor]:
        return make_examples(
            lambda num_examples: make_swiss_roll(
                num_examples=num_examples,
                noise_std=self._noise_std,
                spin=self._spin,
                hole=self._hole,
                rng=rng,
            ),
            size,
        )


def make_swiss_roll(
    *,
    num_examples: int = 100,
    noise_std: float = 0.0,
    spin: float = 1.5,
    hole: bool = False,
    rng: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    r"""Generate a toy manifold dataset based on Swiss roll pattern.

    The implementation is based on
    [`sklearn.datasets.make_swiss_roll`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_swiss_roll.html).

    Args:
        num_examples: The number of examples.
        noise_std: The standard deviation of the Gaussian
            noise.
        spin: The number of spins of the Swiss roll.
        hole: If ``True`` generates the Swiss roll with hole dataset.
        rng: An optional random generator.

    Returns:
        A batch with two items:
            - ``'input'``: a ``BatchedTensor`` of type float and
                shape ``(num_examples, 3)``. This
                tensor represents the input features.
            - ``'target'``: a ``BatchedTensor`` of type float and
                shape ``(num_examples,)``. This tensor represents
                the targets.

    Raises:
        RuntimeError: if one of the parameters is not valid.

    Example usage:

    ```pycon

    >>> from startorch.example import make_swiss_roll
    >>> batch = make_swiss_roll(num_examples=10)
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """
    check_num_examples(num_examples)
    check_std(noise_std, "noise_std")
    check_interval(spin, low=1e-10, high=math.inf, name="spin")
    if hole:
        corners = torch.tensor(
            [[math.pi * (1.5 + i), j * 7] for i in range(3) for j in range(3) if (i != 1 or j != 1)]
        )
        corner_index = torch.multinomial(
            torch.ones(8), num_examples, replacement=True, generator=rng
        )
        parameters = torch.rand(num_examples, 2, generator=rng) * torch.tensor([[math.pi, 7.0]])
        values = corners[corner_index] + parameters
        targets, y = values[:, 0:1], values[:, 1:2]
    else:
        targets = torch.rand(num_examples, 1, generator=rng).mul(2.0).add(1.0).mul(spin * math.pi)
        y = torch.rand(num_examples, 1, generator=rng).mul(21.0)

    x = targets.cos().mul(targets)
    z = targets.sin().mul(targets)

    features = torch.cat((x, y, z), dim=1)
    if noise_std > 0.0:
        features += noise_std * torch.randn(num_examples, 3, generator=rng)
    return {ct.TARGET: targets.flatten(), ct.FEATURE: features}
