r"""Contain the data of instrumental variables."""

from __future__ import annotations

__all__ = ["InstrumentalVariable"]

from typing import TYPE_CHECKING, ClassVar

from coola.validation import validate_finite, validate_ge
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import Ref
from startorch.datasets.base import DatasetModel, add_noise
from startorch.laws import Normal

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class InstrumentalVariable(DatasetModel):
    r"""Implement data with an instrument: a variable that changes the
    treatment, and changes the outcome only through the treatment.

    A hidden confounder changes both the treatment and the outcome:
    ``treatment = strength * instrument + confounding * u + e1`` and
    ``target = effect * treatment + confounding * u + noise_std * e2``,
    with standard Normal values. So the regression of the outcome on the
    treatment is biased, and the ratio of the covariances of the
    instrument with the outcome and with the treatment gives the effect.
    The batch has the keys ``'instrument'``, ``'treatment'`` and
    ``'target'``.

    Args:
        effect: The true effect of the treatment.
        strength: The effect of the instrument on the treatment. A value
            close to 0 gives a weak instrument.
        confounding: The effect of the hidden confounder, non-negative.
        noise_std: The standard deviation of the noise of the outcome.

    Raises:
        TypeError: if an argument is not a number.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.causal import InstrumentalVariable
    >>> sorted(InstrumentalVariable().sample(4, rng=1))
    ['instrument', 'target', 'treatment']

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {"instrument": "input", "treatment": "input"}

    def __init__(
        self,
        *,
        effect: float = 1.0,
        strength: float = 1.0,
        confounding: float = 1.0,
        noise_std: float = 0.1,
    ) -> None:
        validate_finite(effect, name="effect")
        validate_finite(strength, name="strength")
        for name, value in (("confounding", confounding), ("noise_std", noise_std)):
            validate_finite(value, name=name)
            validate_ge(value, 0, name=name)
        super().__init__(
            effect=float(effect),
            strength=float(strength),
            confounding=float(confounding),
            noise_std=float(noise_std),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        confounder = self._args["confounding"] * Ref("confounder")
        treatment = self._args["strength"] * Ref("instrument") + confounder
        outcome = self._args["effect"] * Ref("treatment") + confounder
        variables = {
            "instrument": Normal(),
            "confounder": Normal(),
            "treatment": Normal(mean=treatment),
            ct.TARGET: add_noise(outcome, self._args["noise_std"]),
        }
        return variables, ["instrument", "treatment", ct.TARGET]
