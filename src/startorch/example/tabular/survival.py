r"""Contain an example generator of survival data with censoring."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["Survival"]

import math

import torch
from coola.random import make_torch_generator
from coola.validation import validate_finite, validate_ge, validate_gt, validate_int

from startorch import constants as ct
from startorch.core.field import Field
from startorch.example.tabular.base import FlatExampleGenerator

if TYPE_CHECKING:
    from startorch.core.stream import Stream


class Survival(FlatExampleGenerator):
    r"""Implement an example generator of survival data: event times with
    right censoring.

    The event time follows a Weibull proportional hazards model: the
    cumulative hazard of an example with features ``x`` is
    ``(t / scale) ** shape * exp(x @ coefficients)``. The censoring
    time is exponential and independent of the features. The generator
    creates the keys:

    - ``feature``: standard Normal values, of shape
      ``(*size, feature_size)``;
    - ``time``: the first of the event and censoring times;
    - ``event``: 1 if the event is observed and 0 if it is censored.

    The coefficients are Normal values of variance
    ``1 / feature_size``, drawn from ``seed`` at construction.

    Args:
        feature_size: The number of features, at least 1.
        shape: The shape of the Weibull baseline, greater than 0.
        scale: The scale of the Weibull baseline, greater than 0.
        censoring_scale: The mean of the censoring time, greater than
            0. ``None`` means that no time is censored.
        seed: The seed of the coefficients.

    Raises:
        TypeError: if a parameter has not the right type.
        ValueError: if ``feature_size`` is lower than 1, or a scale or
            the shape is not finite or not greater than 0.

    Example usage:

    ```pycon

    >>> from startorch.example.tabular import Survival
    >>> batch = Survival(feature_size=3, seed=1).generate((10,))
    >>> batch
    {'feature': tensor([[...]]), 'time': tensor([...]), 'event': tensor([...])}

    ```
    """

    def __init__(
        self,
        *,
        feature_size: int = 5,
        shape: float = 1.0,
        scale: float = 1.0,
        censoring_scale: float | None = 1.0,
        seed: int,
    ) -> None:
        super().__init__()
        validate_int(feature_size, name="feature_size")
        validate_ge(feature_size, 1, name="feature_size")
        for name, value in (("shape", shape), ("scale", scale)):
            validate_finite(value, name=name)
            validate_gt(value, 0, name=name)
        if censoring_scale is not None:
            validate_finite(censoring_scale, name="censoring_scale")
            validate_gt(censoring_scale, 0, name="censoring_scale")
            censoring_scale = float(censoring_scale)
        validate_int(seed, name="seed")
        self._feature_size = int(feature_size)
        self._shape = float(shape)
        self._scale = float(scale)
        self._censoring_scale = censoring_scale
        self._seed = int(seed)
        self._coefficients = torch.randn(
            self._feature_size, generator=make_torch_generator(self._seed), device="cpu"
        ) / math.sqrt(self._feature_size)
        self.spec = {
            ct.FEATURE: Field("float", (self._feature_size,), time=False),
            ct.TIME: Field("float", (), time=False),
            ct.EVENT: Field("int", (), time=False),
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
        # -log(1 - U) is a standard exponential value
        hazard = -torch.log1p(
            -torch.rand(num_examples, generator=stream.child("time").torch(device), device=device)
        )
        risk = features @ self._coefficients.to(features)
        time = self._scale * (hazard * torch.exp(-risk)).pow(1.0 / self._shape)
        event = torch.ones(num_examples, dtype=torch.long, device=device)
        if self._censoring_scale is not None:
            uniform = torch.rand(
                num_examples, generator=stream.child("censoring").torch(device), device=device
            )
            censoring = -self._censoring_scale * torch.log1p(-uniform)
            event = (time <= censoring).long()
            time = torch.minimum(time, censoring)
        return {ct.FEATURE: features, ct.TIME: time, ct.EVENT: event}
