r"""Contain the example generators of the binary classification problems
whose classes are two curves in 2d: circles and moons."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["CirclesClassification", "MoonsClassification", "SpiralsClassification"]

import math
from abc import ABC, abstractmethod

import torch
from coola.validation import (
    validate_finite,
    validate_gt,
    validate_isinstance,
    validate_number,
    validate_range,
)

from startorch import constants as ct
from startorch.core.field import Field
from startorch.example.tabular.base import FlatExampleGenerator
from startorch.utils.tensor import add_gaussian_noise, shuffle_batch
from startorch.utils.validation import validate_noise_std

if TYPE_CHECKING:
    from startorch.core.stream import Stream


class _TwoCurvesClassification(FlatExampleGenerator, ABC):
    r"""Define the base class of the binary classification generators
    whose classes are two curves.

    The examples of the class 0 are on the first curve and those of the
    class 1 on the second one. A child class implements
    ``_make_curves``.

    Args:
        shuffle: If ``True``, the examples are shuffled.
        noise_std: The standard deviation of the Gaussian noise.
        ratio: The proportion of the examples in the class 0, in the
            range ``[0, 1]``.

    Raises:
        TypeError: if one of the parameters has an invalid type.
        ValueError: if one of the parameters has an invalid value.
    """

    def __init__(self, *, shuffle: bool = True, noise_std: float = 0.0, ratio: float = 0.5) -> None:
        super().__init__()
        validate_isinstance(shuffle, bool, name="shuffle")
        self._shuffle = shuffle
        self._noise_std = validate_noise_std(noise_std)
        validate_number(ratio, name="ratio")
        validate_range(ratio, 0.0, 1.0, name="ratio")
        self._ratio = float(ratio)
        self.spec = {
            ct.TARGET: Field("int", (), time=False),
            ct.FEATURE: Field("float", (2,), time=False),
        }

    def _generate_flat(
        self, num_examples: int, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        num_first = math.ceil(num_examples * self._ratio)
        num_second = num_examples - num_first
        first, second = self._make_curves(num_first, num_second, device=device)
        features = add_gaussian_noise(
            torch.cat([first, second], dim=0),
            self._noise_std,
            rng=stream.child("noise").torch(device),
        )
        targets = torch.cat(
            [
                torch.zeros(num_first, dtype=torch.long, device=device),
                torch.ones(num_second, dtype=torch.long, device=device),
            ],
            dim=0,
        )
        batch = {ct.TARGET: targets, ct.FEATURE: features}
        if self._shuffle:
            batch = shuffle_batch(batch, rng=stream.child("shuffle").torch(device))
        return batch

    @abstractmethod
    def _make_curves(
        self, num_first: int, num_second: int, *, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Make the points of the two curves, without noise.

        Args:
            num_first: The number of points of the first curve.
            num_second: The number of points of the second curve.
            device: The device of the points.

        Returns:
            The points of the first curve, of shape ``(num_first, 2)``,
                and of the second curve, of shape ``(num_second, 2)``.
        """


class CirclesClassification(_TwoCurvesClassification):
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
        ratio: The proportion of the examples in the class 0, the
            outer circle, in the range ``[0, 1]``.

    Raises:
        TypeError: if one of the parameters is not valid.
        ValueError: if one of the parameters is not valid.

    Example usage:

    ```pycon

    >>> from startorch.example.tabular import CirclesClassification
    >>> generator = CirclesClassification()
    >>> generator
    CirclesClassification(shuffle=True, noise_std=0.0, factor=0.8, ratio=0.5)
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
        super().__init__(shuffle=shuffle, noise_std=noise_std, ratio=ratio)
        validate_number(factor, name="factor")
        validate_range(factor, 0.0, 1.0, high_inclusive=False, name="factor")
        self._factor = float(factor)

    def _make_curves(
        self, num_first: int, num_second: int, *, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 2 * pi is excluded because it is the same point as 0.
        outer = torch.arange(num_first, device=device) * (2 * math.pi / max(num_first, 1))
        inner = torch.arange(num_second, device=device) * (2 * math.pi / max(num_second, 1))
        return (
            torch.stack([outer.cos(), outer.sin()], dim=1),
            torch.stack([inner.cos() * self._factor, inner.sin() * self._factor], dim=1),
        )


class MoonsClassification(_TwoCurvesClassification):
    r"""Implements a binary classification example generator where the
    data are generated with two interleaving half circles in 2d.

    The implementation is based on
    [`sklearn.datasets.make_moons`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_moons.html).

    Args:
        shuffle: If ``True``, the examples are shuffled.
        noise_std: The standard deviation of the Gaussian
            noise.
        ratio: The proportion of the examples in the class 0, the
            outer half circle, in the range ``[0, 1]``.

    Raises:
        TypeError: if one of the parameters has an invalid type.
        ValueError: if one of the parameters has an invalid value.

    Example usage:

    ```pycon

    >>> from startorch.example.tabular import MoonsClassification
    >>> generator = MoonsClassification()
    >>> generator
    MoonsClassification(shuffle=True, noise_std=0.0, ratio=0.5)
    >>> batch = generator.generate((10,))
    >>> batch
    {'target': tensor([...]), 'feature': tensor([[...]])}

    ```
    """

    def _make_curves(
        self, num_first: int, num_second: int, *, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outer = torch.linspace(0, math.pi, num_first, device=device)
        inner = torch.linspace(0, math.pi, num_second, device=device)
        return (
            torch.stack([outer.cos(), outer.sin()], dim=1),
            torch.stack([1.0 - inner.cos(), 0.5 - inner.sin()], dim=1),
        )


class SpiralsClassification(_TwoCurvesClassification):
    r"""Implements a binary classification example generator where the
    data are generated with two interleaved spirals in 2d.

    Both spirals start at the origin and end at a distance of 1 from it,
    after num_turns turns. The second one is the first one rotated
    by a half turn.

    Args:
        shuffle: If ``True``, the examples are shuffled.
        noise_std: The standard deviation of the Gaussian noise.
        num_turns: The number of turns of a spiral, greater than 0.
        ratio: The proportion of the examples in the class 0, in the
            range ``[0, 1]``.

    Raises:
        TypeError: if one of the parameters has an invalid type.
        ValueError: if one of the parameters has an invalid value.

    Example usage:

    ```pycon

    >>> from startorch.example.tabular import SpiralsClassification
    >>> generator = SpiralsClassification()
    >>> generator
    SpiralsClassification(shuffle=True, noise_std=0.0, num_turns=1.5, ratio=0.5)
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
        num_turns: float = 1.5,
        ratio: float = 0.5,
    ) -> None:
        super().__init__(shuffle=shuffle, noise_std=noise_std, ratio=ratio)
        validate_finite(num_turns, name="num_turns")
        validate_gt(num_turns, 0, name="num_turns")
        self._num_turns = float(num_turns)

    def _make_curves(
        self, num_first: int, num_second: int, *, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        first = _make_spiral(num_first, self._num_turns, device=device)
        second = _make_spiral(num_second, self._num_turns, device=device)
        return first, -second


def _make_spiral(num_points: int, num_turns: float, *, device: torch.device) -> torch.Tensor:
    r"""Make the points of an Archimedean spiral from the origin to the
    distance 1.

    Args:
        num_points: The number of points.
        num_turns: The number of turns.
        device: The device of the points.

    Returns:
        The points, of shape ``(num_points, 2)``, from the origin
            outwards.
    """
    radius = torch.linspace(0, 1, num_points, device=device)
    angle = radius * (2 * math.pi * num_turns)
    return torch.stack([radius * angle.cos(), radius * angle.sin()], dim=1)
