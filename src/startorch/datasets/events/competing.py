r"""Contain the survival data with competing risks."""

from __future__ import annotations

__all__ = ["CompetingRisks"]

import math
from typing import TYPE_CHECKING

import torch
from coola.random import make_torch_generator
from coola.validation import validate_finite, validate_ge, validate_gt, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import Constant, Ref
from startorch.datasets.base import DatasetModel
from startorch.datasets.events.utils import FirstIndex, FirstTime
from startorch.laws import Exponential, Normal
from startorch.ops import Cast, Exp, LessEqual, Where

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class CompetingRisks(DatasetModel):
    r"""Implement a survival dataset with competing risks: several causes
    of event, of which only the first one is observed.

    The time of each cause follows an Exponential law whose rate is
    ``exp(features @ coefficients)``, and the censoring time an
    Exponential law. The batch has the keys ``'feature'``, ``'time'`` and
    ``'event'``, which is 0 if the time is censored and ``i + 1`` if the
    cause ``i`` happened first.

    Args:
        num_causes: The number of causes, at least 1.
        feature_size: The number of features, at least 1.
        censoring_scale: The mean censoring time, or ``None`` for no
            censoring.
        seed: The seed of the coefficients.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.events import CompetingRisks
    >>> sorted(CompetingRisks(seed=1).sample(4, rng=1))
    ['event', 'feature', 'time']

    ```
    """

    def __init__(
        self,
        *,
        num_causes: int = 2,
        feature_size: int = 5,
        censoring_scale: float | None = 1.0,
        seed: int,
    ) -> None:
        for name, value in (("num_causes", num_causes), ("feature_size", feature_size)):
            validate_int(value, name=name)
            validate_ge(value, 1, name=name)
        if censoring_scale is not None:
            validate_finite(censoring_scale, name="censoring_scale")
            validate_gt(censoring_scale, 0, name="censoring_scale")
            censoring_scale = float(censoring_scale)
        validate_int(seed, name="seed")
        super().__init__(
            num_causes=int(num_causes),
            feature_size=int(feature_size),
            censoring_scale=censoring_scale,
            seed=int(seed),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_causes, feature_size = self._args["num_causes"], self._args["feature_size"]
        coefficients = torch.randn(
            feature_size,
            num_causes,
            generator=make_torch_generator(self._args["seed"]),
            device="cpu",
        ) / math.sqrt(feature_size)
        first_time, cause = FirstTime()("cause_time"), FirstIndex()("cause_time")
        variables = {
            ct.FEATURE: Normal(shape=(feature_size,)),
            "cause_time": Exponential(shape=(num_causes,))
            * Exp()(-(Ref(ct.FEATURE) @ Constant(coefficients))),
            "first_time": first_time,
            "cause": cause,
        }
        observed = Ref("cause") + 1
        if self._args["censoring_scale"] is None:
            variables[ct.TIME] = Ref("first_time")
            variables[ct.EVENT] = Cast("long", num_categories=num_causes + 1)(observed)
        else:
            variables["censoring"] = self._args["censoring_scale"] * Exponential()
            not_censored = LessEqual()("first_time", "censoring")
            variables[ct.TIME] = Where()(not_censored, "first_time", "censoring")
            variables[ct.EVENT] = Cast("long", num_categories=num_causes + 1)(
                Where()(not_censored, observed, 0)
            )
        return variables, [ct.FEATURE, ct.TIME, ct.EVENT]
