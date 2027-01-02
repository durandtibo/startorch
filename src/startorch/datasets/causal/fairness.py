r"""Contain the data of fairness studies."""

from __future__ import annotations

__all__ = ["biased_classification"]


from coola.validation import (
    validate_finite,
    validate_ge,
    validate_int,
    validate_number,
    validate_range,
)

from startorch import constants as ct
from startorch.core.expr import Ref, shared
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.laws import Bernoulli, Normal
from startorch.ops import Normalize, Sigmoid, Stack


@recipe(difficulty=("bias", "proxy"), budget_ms=5.0)
def biased_classification(
    *,
    feature_size: int = 5,
    group_prob: float = 0.5,
    bias: float = 1.0,
    proxy: float = 1.0,
    sharpness: float = 3.0,
) -> Model:
    r"""Implement a binary classification whose labels are biased against a
    group, with a sensitive attribute, for fairness studies.

    The merit of an example is a standard Normal value that does not
    depend on the sensitive attribute ``a``. The features depend on the
    merit, and on ``a`` through a proxy direction, so removing ``a`` does
    not remove its information. The target is drawn with the probability
    ``sigmoid(sharpness * merit - bias * a)``, and ``'merit_prob'`` is the
    probability without bias, ``sigmoid(sharpness * merit)``.

    The batch has the keys ``'feature'``, ``'sensitive'``, ``'target'``
    and ``'merit_prob'``.

    Args:
        feature_size: The number of features, at least 1.
        group_prob: The probability that ``a`` is 1, in ``[0, 1]``.
        bias: How much the label of the group ``a = 1`` is lowered, in the
            scale of the logit. 0 gives unbiased labels.
        proxy: How much the features depend on ``a``, non-negative.
        sharpness: How much the label depends on the merit, non-negative.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.causal import biased_classification
    >>> sorted(biased_classification().sample(4, rng=1))
    ['feature', 'merit_prob', 'sensitive', 'target']

    ```
    """
    validate_int(feature_size, name="feature_size")
    validate_ge(feature_size, 1, name="feature_size")
    validate_number(group_prob, name="group_prob")
    validate_range(group_prob, 0.0, 1.0, name="group_prob")
    validate_finite(bias, name="bias")
    for name, value in (("proxy", proxy), ("sharpness", sharpness)):
        validate_finite(value, name=name)
        validate_ge(value, 0, name=name)
    feature_size = int(feature_size)
    group_prob = float(group_prob)
    bias = float(bias)
    proxy = float(proxy)
    sharpness = float(sharpness)
    size = feature_size
    group = Ref("sensitive") * 1.0
    mean = Stack()("merit") * Ref("merit_weights") + Stack()("sensitive") * Ref("proxy_weights")
    logit = sharpness * Ref("merit") - bias * group
    variables = {
        "merit_raw": shared(Normal(shape=(size,))),
        "merit_weights": Normalize(p=2.0)("merit_raw"),
        "proxy_raw": shared(Normal(shape=(size,))),
        "proxy_weights": proxy * Normalize(p=2.0)("proxy_raw"),
        "sensitive": Bernoulli(group_prob),
        "merit": Normal(),
        ct.FEATURE: Normal(mean=mean, std=0.5, shape=(size,)),
        ct.TARGET: Bernoulli(Sigmoid()(logit)),
        "merit_prob": Sigmoid()(sharpness * Ref("merit")),
    }
    return Model(
        variables,
        outputs=[ct.FEATURE, "sensitive", ct.TARGET, "merit_prob"],
        roles={
            "feature": "input",
            "target": "target",
            "sensitive": "input",
            "merit_prob": "latent",
        },
    )
