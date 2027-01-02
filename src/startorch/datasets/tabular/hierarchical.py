r"""Contain the hierarchical data."""

from __future__ import annotations

__all__ = ["hierarchical"]


from coola.validation import validate_finite, validate_ge, validate_int

from startorch import constants as ct
from startorch.core.expr import Ref, shared
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.datasets.base import add_noise
from startorch.laws import Integer, Normal
from startorch.ops import ReadRow, Sum


@recipe(difficulty=("num_groups", "noise_std"), budget_ms=5.0)
def hierarchical(
    *,
    num_groups: int = 10,
    feature_size: int = 5,
    intercept_std: float = 1.0,
    slope_std: float = 0.5,
    noise_std: float = 0.1,
) -> Model:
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

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import hierarchical
    >>> sorted(hierarchical().sample(4, rng=1))
    ['feature', 'group', 'target']

    ```
    """
    for name, value in (("num_groups", num_groups), ("feature_size", feature_size)):
        validate_int(value, name=name)
        validate_ge(value, 1, name=name)
    stds = {"intercept_std": intercept_std, "slope_std": slope_std, "noise_std": noise_std}
    for name, value in stds.items():
        validate_finite(value, name=name)
        validate_ge(value, 0, name=name)
    num_groups = int(num_groups)
    feature_size = int(feature_size)
    group_weights = Ref("weights") + ReadRow()(ct.GROUP, "slopes")
    score = ReadRow()(ct.GROUP, "intercepts") + Sum()(Ref(ct.FEATURE) * group_weights)
    variables = {
        "weights": shared(Normal(std=feature_size**-0.5, shape=(feature_size,))),
        "intercepts": shared(intercept_std * Normal(shape=(num_groups,))),
        "slopes": shared(slope_std * Normal(shape=(num_groups, feature_size))),
        ct.GROUP: Integer(0, num_groups),
        ct.FEATURE: Normal(shape=(feature_size,)),
        ct.TARGET: add_noise(score, noise_std),
    }
    return Model(
        variables,
        outputs=[ct.GROUP, ct.FEATURE, ct.TARGET],
        roles={"feature": "input", "target": "target", "group": "input"},
    )
