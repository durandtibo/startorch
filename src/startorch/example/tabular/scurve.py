r"""Contain the example generator of the S curve manifold."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["SCurve"]

import math

import torch

from startorch import constants as ct
from startorch.core.field import Field
from startorch.example.tabular.base import FlatExampleGenerator
from startorch.utils.tensor import add_gaussian_noise
from startorch.utils.validation import validate_noise_std

if TYPE_CHECKING:
    from startorch.core.stream import Stream


class SCurve(FlatExampleGenerator):
    r"""Implement a manifold example generator based on the S curve.

    The implementation is based on
    [`sklearn.datasets.make_s_curve`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_s_curve.html).
    The target is the position ``t`` along the curve, uniform in
    ``[-1.5 pi, 1.5 pi)``, and the features are
    ``(sin(t), y, sign(t) * (cos(t) - 1))`` with ``y`` uniform in
    ``[0, 2)``.

    Args:
        noise_std: The standard deviation of the Gaussian noise.

    Raises:
        TypeError: if ``noise_std`` is not a number.
        ValueError: if ``noise_std`` is negative or not finite.

    Example usage:

    ```pycon

    >>> from startorch.example.tabular import SCurve
    >>> generator = SCurve()
    >>> generator
    SCurve(noise_std=0.0)
    >>> generator.generate((10,))
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(self, *, noise_std: float = 0.0) -> None:
        super().__init__()
        self._noise_std = validate_noise_std(noise_std)
        self.spec = {
            ct.TARGET: Field("float", (), time=False),
            ct.FEATURE: Field("float", (3,), time=False),
        }

    def _generate_flat(
        self, num_examples: int, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        uniform = torch.rand(
            num_examples, 2, generator=stream.child("positions").torch(device), device=device
        )
        t = 3.0 * math.pi * (uniform[:, 0] - 0.5)
        features = torch.stack([t.sin(), 2.0 * uniform[:, 1], t.sign() * (t.cos() - 1.0)], dim=1)
        features = add_gaussian_noise(
            features, self._noise_std, rng=stream.child("noise").torch(device)
        )
        return {ct.TARGET: t, ct.FEATURE: features}
