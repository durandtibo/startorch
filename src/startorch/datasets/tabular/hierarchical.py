r"""Contain the hierarchical data."""

from __future__ import annotations

__all__ = ["Hierarchical"]

import math
from typing import TYPE_CHECKING

import torch
from coola.random import make_torch_generator
from coola.validation import validate_finite, validate_ge, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import Ref
from startorch.datasets.base import DatasetModel, add_noise
from startorch.laws import Integer, Normal
from startorch.ops import Lookup, Lut, Stack, Sum

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class Hierarchical(DatasetModel):
    r"""Implement grouped regression data with random effects, the data of
    mixed-effects and multilevel models.

    Each example belongs to a group ``g`` drawn uniformly, and
    ``target = intercept[g] + feature @ (weights + slope[g]) + noise``.
    The weights are shared by all the groups, and the intercepts and the
    slopes of the groups are Normal. The features are standard Normal. The
    batch has the keys ``'group'``, ``'feature'`` and ``'target'``.

    Args:
        num_groups: The number of groups, at least 1.
        feature_size: The number of features, at least 1.
        intercept_std: The standard deviation of the intercepts of the
            groups, non-negative.
        slope_std: The standard deviation of the slopes of the groups,
            non-negative.
        noise_std: The standard deviation of the noise of the target.
        seed: The seed of the effects.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import Hierarchical
    >>> sorted(Hierarchical(seed=1).sample(4, rng=1))
    ['feature', 'group', 'target']

    ```
    """

    def __init__(
        self,
        *,
        num_groups: int = 10,
        feature_size: int = 5,
        intercept_std: float = 1.0,
        slope_std: float = 0.5,
        noise_std: float = 0.1,
        seed: int,
    ) -> None:
        for name, value in (("num_groups", num_groups), ("feature_size", feature_size)):
            validate_int(value, name=name)
            validate_ge(value, 1, name=name)
        stds = {"intercept_std": intercept_std, "slope_std": slope_std, "noise_std": noise_std}
        for name, value in stds.items():
            validate_finite(value, name=name)
            validate_ge(value, 0, name=name)
        validate_int(seed, name="seed")
        super().__init__(
            num_groups=int(num_groups),
            feature_size=int(feature_size),
            **{name: float(value) for name, value in stds.items()},
            seed=int(seed),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_groups, feature_size = self._args["num_groups"], self._args["feature_size"]
        generator = make_torch_generator(self._args["seed"])
        weights = torch.randn(feature_size, generator=generator, device="cpu") / math.sqrt(
            feature_size
        )
        intercepts = self._args["intercept_std"] * torch.randn(
            num_groups, generator=generator, device="cpu"
        )
        slopes = self._args["slope_std"] * torch.randn(
            num_groups, feature_size, generator=generator, device="cpu"
        )
        group_weights = Lookup(weights + slopes)(Stack()(ct.GROUP))
        score = Lut(intercepts)(ct.GROUP) + Sum()(Ref(ct.FEATURE) * group_weights)
        variables = {
            ct.GROUP: Integer(0, num_groups),
            ct.FEATURE: Normal(shape=(feature_size,)),
            ct.TARGET: add_noise(score, self._args["noise_std"]),
        }
        return variables, [ct.GROUP, ct.FEATURE, ct.TARGET]
