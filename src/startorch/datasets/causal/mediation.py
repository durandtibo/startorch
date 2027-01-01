r"""Contain the mediation study."""

from __future__ import annotations

__all__ = ["Mediation"]

import math
from typing import TYPE_CHECKING

import torch
from coola.random import make_torch_generator
from coola.validation import validate_finite, validate_ge, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.core import Constant, Ref
from startorch.datasets.base import DatasetModel, add_noise
from startorch.laws import Bernoulli, Normal
from startorch.ops import Sigmoid

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class Mediation(DatasetModel):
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
        seed: The seed of the coefficients.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.causal import Mediation
    >>> batch = Mediation(seed=1).sample(4, rng=1)
    >>> sorted(batch)
    ['direct_effect', 'feature', 'indirect_effect', 'mediator', 'target', 'treatment']

    ```
    """

    def __init__(
        self,
        *,
        feature_size: int = 5,
        treatment_effect: float = 1.0,
        mediator_effect: float = 1.0,
        direct_effect: float = 0.5,
        confounding: float = 1.0,
        noise_std: float = 0.5,
        seed: int,
    ) -> None:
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
        validate_int(seed, name="seed")
        super().__init__(
            feature_size=int(feature_size),
            **{name: float(value) for name, value in (effects | scales).items()},
            seed=int(seed),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        args = self._args
        size = args["feature_size"]
        generator = make_torch_generator(args["seed"])
        treatment_weights, mediator_weights, outcome_weights = (
            torch.randn(size, generator=generator, device="cpu") / math.sqrt(size) for _ in range(3)
        )
        features = Ref(ct.FEATURE)
        logit = args["confounding"] * (features @ Constant(treatment_weights))
        mediator = args["treatment_effect"] * Ref("treatment") + features @ Constant(
            mediator_weights
        )
        outcome = (
            args["direct_effect"] * Ref("treatment")
            + args["mediator_effect"] * Ref("mediator")
            + features @ Constant(outcome_weights)
        )
        variables = {
            ct.FEATURE: Normal(shape=(size,)),
            "treatment": Bernoulli(Sigmoid()(logit)),
            "mediator": add_noise(mediator, args["noise_std"]),
            ct.TARGET: add_noise(outcome, args["noise_std"]),
            "direct_effect": Constant(args["direct_effect"]),
            "indirect_effect": Constant(args["treatment_effect"] * args["mediator_effect"]),
        }
        outputs = [ct.FEATURE, "treatment", "mediator", ct.TARGET]
        return variables, [*outputs, "direct_effect", "indirect_effect"]
