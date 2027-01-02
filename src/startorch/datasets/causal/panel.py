r"""Contain the panel data with a staggered treatment."""

from __future__ import annotations

__all__ = ["StaggeredAdoption"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_finite, validate_ge, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.core import Constant, Ref
from startorch.datasets.base import DatasetModel, add_noise
from startorch.laws import Bernoulli, Integer, Normal
from startorch.ops import Cast, Cumsum, Sigmoid

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class StaggeredAdoption(DatasetModel):
    r"""Implement a panel of units followed over time, which adopt a
    treatment at different times, with the true effects.

    Each example is a panel. The outcome of the unit ``i`` at the step
    ``t`` is ``a_i + b_t + treatment * effect + noise``, with a standard
    Normal unit effect ``a_i`` and time effect ``b_t``, so the trends are
    parallel. A unit is treated from its adoption step, uniform in
    ``[first_adoption, last_adoption]``, or never. It adopts with the
    probability ``sigmoid(selection * a_i)``, so the units that adopt
    have not the same level as the others. The effect is
    ``average_effect`` at the adoption step and grows by ``effect_growth``
    at each following step.

    The batch has the keys ``'target'``, ``'treatment'`` and
    ``'effect'``, of shape ``(num_examples, time, num_units)``, and
    ``'adoption'``, the adoption step of each unit or -1 for a unit that
    never adopts, of shape ``(num_examples, num_units)``. The effect of
    the untreated steps is 0. ``do(treatment=0)`` gives the
    counterfactual outcomes, with the same noise.

    Args:
        num_units: The number of units of a panel, at least 1.
        first_adoption: The first possible adoption step, at least 0.
        last_adoption: The last possible adoption step, at least
            ``first_adoption``.
        average_effect: The effect at the adoption step.
        effect_growth: The increase of the effect at each step after the
            adoption.
        selection: How much the unit effect drives the adoption,
            non-negative.
        noise_std: The standard deviation of the noise of the outcome,
            non-negative.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.causal import StaggeredAdoption
    >>> batch = StaggeredAdoption(num_units=4).sample(2, sizes={"time": 12}, rng=1)
    >>> batch["target"].shape, batch["adoption"].shape
    (torch.Size([2, 12, 4]), torch.Size([2, 4]))

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {
        "treatment": "input",
        "adoption": "input",
        "effect": "latent",
    }

    def __init__(
        self,
        *,
        num_units: int = 20,
        first_adoption: int = 3,
        last_adoption: int = 8,
        average_effect: float = 1.0,
        effect_growth: float = 0.0,
        selection: float = 1.0,
        noise_std: float = 0.1,
    ) -> None:
        validate_int(num_units, name="num_units")
        validate_ge(num_units, 1, name="num_units")
        validate_int(first_adoption, name="first_adoption")
        validate_ge(first_adoption, 0, name="first_adoption")
        validate_int(last_adoption, name="last_adoption")
        validate_ge(last_adoption, first_adoption, name="last_adoption")
        effects = {"average_effect": average_effect, "effect_growth": effect_growth}
        for name, value in effects.items():
            validate_finite(value, name=name)
        scales = {"selection": selection, "noise_std": noise_std}
        for name, value in scales.items():
            validate_finite(value, name=name)
            validate_ge(value, 0, name=name)
        super().__init__(
            num_units=int(num_units),
            first_adoption=int(first_adoption),
            last_adoption=int(last_adoption),
            **{name: float(value) for name, value in (effects | scales).items()},
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        args = self._args
        shape = (args["num_units"],)
        # the index of the step, from 0, broadcast over the units
        step = Cumsum()(Constant(torch.ones(1, dtype=torch.long, device="cpu"), axes="time")) - 1
        variables = {
            "unit_effect": Normal(shape=shape),
            "time_effect": Normal(shape=(1,), axes="time"),
            "adopts": Bernoulli(Sigmoid()(args["selection"] * Ref("unit_effect"))),
            "date": Integer(args["first_adoption"], args["last_adoption"] + 1, shape=shape),
            # -1 for the units that never adopt
            "adoption": Ref("adopts") * (Ref("date") + 1) - 1,
            "step": step,
            "treatment": Cast("long")(Ref("date") <= Ref("step")) * Ref("adopts"),
            "effect": Cast(torch.get_default_dtype())("treatment")
            * (args["average_effect"] + args["effect_growth"] * (Ref("step") - Ref("date"))),
        }
        mean = Ref("unit_effect") + Ref("time_effect") + Ref("treatment") * Ref("effect")
        variables[ct.TARGET] = add_noise(mean, args["noise_std"], shape)
        return variables, [ct.TARGET, "treatment", "effect", "adoption"]
