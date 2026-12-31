r"""Contain an example generator to generate manifold data using the
Swiss roll pattern."""

from __future__ import annotations

from typing import TYPE_CHECKING

from coola.validation import validate_finite, validate_ge, validate_isinstance

from startorch.core.field import Field
from startorch.utils.tensor import add_gaussian_noise

__all__ = ["SwissRoll"]

import math

import torch

from startorch import constants as ct
from startorch.example.tabular.base import FlatExampleGenerator
from startorch.utils.validation import validate_noise_std

if TYPE_CHECKING:
    from startorch.core.stream import Stream


class SwissRoll(FlatExampleGenerator):
    r"""Implements a manifold example generator based on the Swiss roll
    pattern.

    The implementation is based on
    [`sklearn.datasets.make_swiss_roll`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_swiss_roll.html).

    Args:
        noise_std: The standard deviation of the Gaussian noise.
        spin: The number of spins of the Swiss roll without a hole.
            ``None`` means 1.5. It cannot be given with
            ``hole=True``.
        hole: If ``True`` generates the Swiss roll with a hole.

    Raises:
        TypeError: if ``noise_std`` or ``spin`` is not a number or ``hole``
            is not a ``bool``.
        ValueError: if one of the parameters is not valid, or if
            ``spin`` is given while ``hole`` is ``True``.

    Example usage:

    ```pycon

    >>> from startorch.example.tabular import SwissRoll
    >>> generator = SwissRoll()
    >>> generator
    SwissRoll(noise_std=0.0, spin=None, hole=False)
    >>> batch = generator.generate((10,))
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(
        self,
        *,
        noise_std: float = 0.0,
        spin: float | None = None,
        hole: bool = False,
    ) -> None:
        super().__init__()
        self._noise_std = validate_noise_std(noise_std)

        validate_isinstance(hole, bool, name="hole")
        self._hole = hole
        if spin is not None:
            validate_finite(spin, name="spin")
            validate_ge(spin, 1e-10, name="spin")
            if hole:
                msg = "`spin` cannot be given if `hole` is True: the hole has a fixed shape"
                raise ValueError(msg)
            spin = float(spin)
        self._spin = spin
        self.spec = {
            ct.TARGET: Field("float", (), time=False),
            ct.FEATURE: Field("float", (3,), time=False),
        }

    def _generate_flat(
        self, num_examples: int, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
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
            corner_index = torch.randint(
                len(corners),
                (num_examples,),
                generator=stream.child("corner").torch(device),
                device=device,
            )
            parameters = torch.rand(
                num_examples, 2, generator=stream.child("position").torch(device), device=device
            ) * torch.tensor([[math.pi, 7.0]], device=device)
            values = corners[corner_index] + parameters
            targets, y = values[:, 0:1], values[:, 1:2]
        else:
            targets = (
                torch.rand(
                    num_examples, 1, generator=stream.child("position").torch(device), device=device
                )
                .mul(2.0)
                .add(1.0)
                .mul((1.5 if self._spin is None else self._spin) * math.pi)
            )
            y = torch.rand(
                num_examples, 1, generator=stream.child("height").torch(device), device=device
            ).mul(21.0)

        x = targets.cos().mul(targets)
        z = targets.sin().mul(targets)

        features = torch.cat((x, y, z), dim=1)
        features = add_gaussian_noise(
            features, self._noise_std, rng=stream.child("noise").torch(device)
        )
        return {ct.TARGET: targets.flatten(), ct.FEATURE: features}
