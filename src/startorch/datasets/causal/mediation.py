r"""Contain the mediation study."""

from __future__ import annotations

__all__ = ["mediation"]


from coola.validation import validate_finite, validate_ge, validate_int

from startorch import constants as ct
from startorch.core.expr import Constant, Ref, shared
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.datasets.base import add_noise
from startorch.laws import Bernoulli, Normal
from startorch.ops import Sigmoid


@recipe(difficulty=("feature_size", "confounding", "noise_std"), budget_ms=5.0)
def mediation(
    *,
    feature_size: int = 5,
    treatment_effect: float = 1.0,
    mediator_effect: float = 1.0,
    direct_effect: float = 0.5,
    confounding: float = 1.0,
    noise_std: float = 0.5,
) -> Model:
    r"""Implement a study where a treatment changes the outcome directly
    and through a mediator, with the true effects.

    The features drive the treatment, the mediator and the outcome:
    ``mediator = treatment_effect * treatment + w_m @ feature + noise``
    and ``target = direct_effect * treatment + mediator_effect * mediator
    + w_y @ feature + noise``. So the direct effect of the treatment is
    ``direct_effect``, the indirect one
    ``treatment_effect * mediator_effect`` and the total effect their
    sum.

    The batch has the keys ``'feature'``, ``'treatment'``,
    ``'mediator'``, ``'target'``, and ``'direct_effect'`` and
    ``'indirect_effect'``, the same for all the examples.
    ``do(treatment=...)`` and ``do(mediator=...)`` give the
    interventions.

    Args:
        feature_size: The number of features, at least 1.
        treatment_effect: The effect of the treatment on the mediator.
        mediator_effect: The effect of the mediator on the outcome.
        direct_effect: The effect of the treatment on the outcome that
            does not go through the mediator.
        confounding: How much the features drive the treatment,
            non-negative. 0 gives a randomized treatment.
        noise_std: The standard deviation of the noise of the mediator
            and of the outcome, non-negative.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.causal import mediation
    >>> batch = mediation().sample(4, rng=1)
    >>> sorted(batch)
    ['direct_effect', 'feature', 'indirect_effect', 'mediator', 'target', 'treatment']

    ```
    """
    validate_int(feature_size, name="feature_size")
    validate_ge(feature_size, 1, name="feature_size")
    effects = {
        "treatment_effect": treatment_effect,
        "mediator_effect": mediator_effect,
        "direct_effect": direct_effect,
    }
    for name, value in effects.items():
        validate_finite(value, name=name)
    scales = {"confounding": confounding, "noise_std": noise_std}
    for name, value in scales.items():
        validate_finite(value, name=name)
        validate_ge(value, 0, name=name)
    feature_size = int(feature_size)
    size = feature_size
    features = Ref(ct.FEATURE)
    logit = confounding * (features @ Ref("treatment_weights"))
    mediator = treatment_effect * Ref("treatment") + features @ Ref("mediator_weights")
    outcome = (
        direct_effect * Ref("treatment")
        + mediator_effect * Ref("mediator")
        + features @ Ref("outcome_weights")
    )
    variables = {
        "treatment_weights": shared(Normal(std=size**-0.5, shape=(size,))),
        "mediator_weights": shared(Normal(std=size**-0.5, shape=(size,))),
        "outcome_weights": shared(Normal(std=size**-0.5, shape=(size,))),
        ct.FEATURE: Normal(shape=(size,)),
        "treatment": Bernoulli(Sigmoid()(logit)),
        "mediator": add_noise(mediator, noise_std),
        ct.TARGET: add_noise(outcome, noise_std),
        "direct_effect": Constant(direct_effect),
        "indirect_effect": Constant(treatment_effect * mediator_effect),
    }
    outputs = [ct.FEATURE, "treatment", "mediator", ct.TARGET]
    return Model(
        variables,
        outputs=[*outputs, "direct_effect", "indirect_effect"],
        roles={
            "feature": "input",
            "target": "target",
            "treatment": "input",
            "mediator": "input",
            "direct_effect": "latent",
            "indirect_effect": "latent",
        },
    )
