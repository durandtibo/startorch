r"""Contain the example generator of anomaly detection problems."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["Anomaly"]

import math

import torch
from coola.random import make_torch_generator
from coola.validation import (
    validate_finite,
    validate_ge,
    validate_gt,
    validate_int,
    validate_number,
    validate_range,
)

from startorch import constants as ct
from startorch.core.field import Field
from startorch.example.tabular.base import FlatExampleGenerator

if TYPE_CHECKING:
    from startorch.core.stream import Stream


class Anomaly(FlatExampleGenerator):
    r"""Implement an example generator of normal data and labelled
    anomalies.

    A normal example is ``z @ factors + 0.1 * e``, with standard Normal
    values ``z`` of size ``latent_size`` and ``e``: the normal data are
    close to a subspace. An anomaly has independent features uniform in
    ``[-scale, scale)``. The generator creates the keys ``target``, 1 for
    an anomaly and 0 otherwise, and ``feature``.

    The factors are Normal values of variance ``1 / latent_size``, drawn
    from ``seed`` at construction.

    Args:
        feature_size: The number of features, at least 1.
        latent_size: The dimension of the subspace of the normal data,
            at least 1.
        rate: The probability that an example is an anomaly, in
            ``[0, 1]``.
        scale: The half width of the range of the anomalies, greater
            than 0.
        seed: The seed of the factors.

    Raises:
        TypeError: if a parameter has not the right type.
        ValueError: if a parameter is not in its range.

    Example usage:

    ```pycon

    >>> from startorch.example.tabular import Anomaly
    >>> Anomaly(feature_size=5, seed=1).generate((10,))
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def __init__(
        self,
        *,
        feature_size: int = 10,
        latent_size: int = 2,
        rate: float = 0.05,
        scale: float = 3.0,
        seed: int,
    ) -> None:
        super().__init__()
        for name, value in (("feature_size", feature_size), ("latent_size", latent_size)):
            validate_int(value, name=name)
            validate_ge(value, 1, name=name)
        validate_number(rate, name="rate")
        validate_range(rate, 0.0, 1.0, name="rate")
        validate_finite(scale, name="scale")
        validate_gt(scale, 0, name="scale")
        validate_int(seed, name="seed")
        self._feature_size = int(feature_size)
        self._latent_size = int(latent_size)
        self._rate = float(rate)
        self._scale = float(scale)
        self._seed = int(seed)
        self._factors = torch.randn(
            self._latent_size,
            self._feature_size,
            generator=make_torch_generator(self._seed),
            device="cpu",
        ) / math.sqrt(self._latent_size)
        self.spec = {
            ct.TARGET: Field("int", (), time=False),
            ct.FEATURE: Field("float", (self._feature_size,), time=False),
        }

    def _generate_flat(
        self, num_examples: int, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        anomaly = (
            torch.rand(num_examples, generator=stream.child("target").torch(device), device=device)
            < self._rate
        )
        latent = torch.randn(
            num_examples,
            self._latent_size,
            generator=stream.child("latent").torch(device),
            device=device,
        )
        noise = torch.randn(
            num_examples,
            self._feature_size,
            generator=stream.child("noise").torch(device),
            device=device,
        )
        normal = latent @ self._factors.to(latent) + 0.1 * noise
        uniform = torch.rand(
            num_examples,
            self._feature_size,
            generator=stream.child("anomaly").torch(device),
            device=device,
        )
        features = torch.where(anomaly.unsqueeze(1), self._scale * (2.0 * uniform - 1.0), normal)
        return {ct.TARGET: anomaly.long(), ct.FEATURE: features}
