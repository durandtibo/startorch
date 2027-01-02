r"""Contain the survival data with competing risks."""

from __future__ import annotations

__all__ = ["competing_risks"]


from coola.validation import validate_finite, validate_ge, validate_gt, validate_int

from startorch import constants as ct
from startorch.core.expr import Ref, shared
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.datasets.events.utils import FirstIndex, FirstTime
from startorch.laws import Exponential, Normal
from startorch.ops import Cast, Exp, LessEqual, Where


@recipe(difficulty=("num_causes", "censoring_scale"), budget_ms=5.0)
def competing_risks(
    *,
    num_causes: int = 2,
    feature_size: int = 5,
    censoring_scale: float | None = 1.0,
) -> Model:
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

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.events import competing_risks
    >>> sorted(competing_risks().sample(4, rng=1))
    ['event', 'feature', 'time']

    ```
    """
    for name, value in (("num_causes", num_causes), ("feature_size", feature_size)):
        validate_int(value, name=name)
        validate_ge(value, 1, name=name)
    if censoring_scale is not None:
        validate_finite(censoring_scale, name="censoring_scale")
        validate_gt(censoring_scale, 0, name="censoring_scale")
        censoring_scale = float(censoring_scale)
    num_causes = int(num_causes)
    feature_size = int(feature_size)
    first_time, cause = FirstTime()("cause_time"), FirstIndex()("cause_time")
    variables = {
        "coefficients": shared(Normal(std=feature_size**-0.5, shape=(feature_size, num_causes))),
        ct.FEATURE: Normal(shape=(feature_size,)),
        "cause_time": Exponential(shape=(num_causes,))
        * Exp()(-(Ref(ct.FEATURE) @ Ref("coefficients"))),
        "first_time": first_time,
        "cause": cause,
    }
    observed = Ref("cause") + 1
    if censoring_scale is None:
        variables[ct.TIME] = Ref("first_time")
        variables[ct.EVENT] = Cast("long", num_categories=num_causes + 1)(observed)
    else:
        variables["censoring"] = censoring_scale * Exponential()
        not_censored = LessEqual()("first_time", "censoring")
        variables[ct.TIME] = Where()(not_censored, "first_time", "censoring")
        variables[ct.EVENT] = Cast("long", num_categories=num_causes + 1)(
            Where()(not_censored, observed, 0)
        )
    return Model(
        variables,
        outputs=[ct.FEATURE, ct.TIME, ct.EVENT],
        roles={"feature": "input", "time": "target", "event": "target"},
    )
