r"""Contain the in-context regression task."""

from __future__ import annotations

__all__ = ["in_context_regression"]

import math

from coola.validation import validate_finite, validate_ge, validate_int

from startorch import constants as ct
from startorch.core.expr import Ref
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.datasets.base import add_noise
from startorch.laws import Normal
from startorch.ops import Sum


@recipe(difficulty=("feature_size", "noise_std"), budget_ms=5.0, defaults={"row": 100})
def in_context_regression(*, feature_size: int = 5, noise_std: float = 0.1) -> Model:
    r"""Implement in-context linear regression: each sequence has its own
    weights, which a model has to infer from the pairs of features and
    targets that it has already read.

    The rows of the table are the axis ``'row'``:
    ``target[t] = feature[t] @ weights / sqrt(feature_size) + noise``,
    where the weights are drawn once for each sequence from a standard
    Normal law, as are the features. The batch has the keys ``'feature'``,
    of shape ``(num_examples, rows, feature_size)``, ``'target'``, of
    shape ``(num_examples, rows)``, and ``'weights'``, the truth, of
    shape ``(num_examples, feature_size)``.

    Difficulty: ``feature_size`` and ``noise_std``.

    Args:
        feature_size: The number of features, at least 1.
        noise_std: The standard deviation of the noise of the target.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.sequence import in_context_regression
    >>> sorted(in_context_regression().sample(2, sizes={"row": 5}, rng=1))
    ['feature', 'target', 'weights']

    ```
    """
    validate_int(feature_size, name="feature_size")
    validate_ge(feature_size, 1, name="feature_size")
    validate_finite(noise_std, name="noise_std")
    validate_ge(noise_std, 0, name="noise_std")
    feature_size = int(feature_size)
    noise_std = float(noise_std)
    size = feature_size
    score = Sum()(Ref(ct.FEATURE) * Ref("weights")) / math.sqrt(size)
    variables = {
        "weights": Normal(shape=(size,)),
        ct.FEATURE: Normal(shape=(size,), axes="row"),
        ct.TARGET: add_noise(score, noise_std),
    }
    return Model(
        variables,
        outputs=[ct.FEATURE, ct.TARGET, "weights"],
        roles={"feature": "input", "target": "target", "weights": "latent"},
    )
