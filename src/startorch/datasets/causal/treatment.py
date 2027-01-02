r"""Contain the data of treatment effect and uplift studies."""

from __future__ import annotations

__all__ = ["treatment_effect"]


from coola.validation import (
    validate_finite,
    validate_ge,
    validate_int,
    validate_isinstance,
)

from startorch import constants as ct
from startorch.core.expr import Ref, shared
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.datasets.base import add_noise
from startorch.laws import Bernoulli, Normal
from startorch.ops import Normalize, Sigmoid


@recipe(
    difficulty=("confounding", "hidden_confounding", "heterogeneity", "noise_std"), budget_ms=5.0
)
def treatment_effect(
    *,
    feature_size: int = 5,
    average_effect: float = 1.0,
    heterogeneity: float = 0.5,
    confounding: float = 1.0,
    hidden_confounding: float = 0.0,
    noise_std: float = 0.1,
    binary: bool = False,
) -> Model:
    r"""Implement an observational study of a binary treatment, with the
    true effect of the treatment for each example.

    The treatment depends on the features and on a hidden confounder,
    which also change the outcome, so the difference of the mean outcomes
    of the treated and of the others is biased. The true effect is linear
    in the features, with the mean ``average_effect``.

    The batch has the keys ``'feature'``, ``'treatment'``, ``'target'``
    and ``'effect'``, the difference between the expected outcomes with
    and without treatment of the example. With ``binary=True``, the
    outcome is 0 or 1 and the effect is a difference of probabilities, the
    uplift.

    ``do(treatment=1)`` and ``do(treatment=0)`` give the counterfactual
    outcomes, with the same noise.

    Args:
        feature_size: The number of features, at least 1.
        average_effect: The mean effect over the examples.
        heterogeneity: The standard deviation of the effect over the
            examples, non-negative.
        confounding: How much the features drive the treatment,
            non-negative. 0 gives a randomized trial, if
            ``hidden_confounding`` is also 0.
        hidden_confounding: How much a variable that is not in the batch
            drives the treatment and the outcome, non-negative.
        noise_std: The standard deviation of the noise of the outcome. It
            is not used if ``binary`` is ``True``.
        binary: If ``True``, the outcome is 0 or 1.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.causal import treatment_effect
    >>> sorted(treatment_effect().sample(4, rng=1))
    ['effect', 'feature', 'target', 'treatment']

    ```
    """
    validate_int(feature_size, name="feature_size")
    validate_ge(feature_size, 1, name="feature_size")
    validate_finite(average_effect, name="average_effect")
    scales = {
        "heterogeneity": heterogeneity,
        "confounding": confounding,
        "hidden_confounding": hidden_confounding,
        "noise_std": noise_std,
    }
    for name, value in scales.items():
        validate_finite(value, name=name)
        validate_ge(value, 0, name=name)
    validate_isinstance(binary, bool, name="binary")
    feature_size = int(feature_size)
    average_effect = float(average_effect)
    size = feature_size
    logit = confounding * (Ref(ct.FEATURE) @ Ref("treatment_weights")) + hidden_confounding * Ref(
        "confounder"
    )
    baseline = Ref(ct.FEATURE) @ Ref("outcome_weights") + hidden_confounding * Ref("confounder")
    effect = average_effect + Ref(ct.FEATURE) @ Ref("effect_weights")
    outcome = Ref("baseline") + Ref("treatment") * Ref("shift")
    variables = {
        "treatment_raw": shared(Normal(shape=(size,))),
        # unit directions: the standard deviation of the projection of the features is 1
        "treatment_weights": Normalize(p=2.0)("treatment_raw"),
        "outcome_weights": shared(Normal(std=size**-0.5, shape=(size,))),
        "effect_raw": shared(Normal(shape=(size,))),
        "effect_weights": heterogeneity * Normalize(p=2.0)("effect_raw"),
        ct.FEATURE: Normal(shape=(size,)),
        "confounder": Normal(),
        "treatment": Bernoulli(Sigmoid()(logit)),
        "baseline": baseline,
        "shift": effect,
    }
    if binary:
        variables[ct.TARGET] = Bernoulli(Sigmoid()(outcome))
        variables["effect"] = Sigmoid()(Ref("baseline") + "shift") - Sigmoid()("baseline")
    else:
        variables[ct.TARGET] = add_noise(outcome, noise_std)
        variables["effect"] = Ref("shift")
    return Model(
        variables,
        outputs=[ct.FEATURE, "treatment", ct.TARGET, "effect"],
        roles={"feature": "input", "target": "target", "treatment": "input", "effect": "latent"},
    )
