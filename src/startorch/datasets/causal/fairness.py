r"""Contain the data of fairness studies."""

from __future__ import annotations

__all__ = ["BiasedClassification"]

from typing import TYPE_CHECKING

import torch
from coola.random import make_torch_generator
from coola.validation import (
    validate_finite,
    validate_ge,
    validate_int,
    validate_number,
    validate_range,
)
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import Constant, Ref
from startorch.datasets.base import DatasetModel
from startorch.laws import Bernoulli, Normal
from startorch.ops import Sigmoid, Stack

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class BiasedClassification(DatasetModel):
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
        seed: The seed of the directions of the features.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.causal import BiasedClassification
    >>> sorted(BiasedClassification(seed=1).sample(4, rng=1))
    ['feature', 'merit_prob', 'sensitive', 'target']

    ```
    """

    def __init__(
        self,
        *,
        feature_size: int = 5,
        group_prob: float = 0.5,
        bias: float = 1.0,
        proxy: float = 1.0,
        sharpness: float = 3.0,
        seed: int,
    ) -> None:
        validate_int(feature_size, name="feature_size")
        validate_ge(feature_size, 1, name="feature_size")
        validate_number(group_prob, name="group_prob")
        validate_range(group_prob, 0.0, 1.0, name="group_prob")
        validate_finite(bias, name="bias")
        for name, value in (("proxy", proxy), ("sharpness", sharpness)):
            validate_finite(value, name=name)
            validate_ge(value, 0, name=name)
        validate_int(seed, name="seed")
        super().__init__(
            feature_size=int(feature_size),
            group_prob=float(group_prob),
            bias=float(bias),
            proxy=float(proxy),
            sharpness=float(sharpness),
            seed=int(seed),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        args = self._args
        size = args["feature_size"]
        generator = make_torch_generator(args["seed"])
        merit_weights, proxy_weights = (
            torch.randn(size, generator=generator, device="cpu") for _ in range(2)
        )
        merit_weights = merit_weights / merit_weights.norm()
        proxy_weights = proxy_weights / proxy_weights.norm()
        group = Ref("sensitive") * 1.0
        mean = Stack()("merit") * Constant(merit_weights) + Stack()("sensitive") * Constant(
            args["proxy"] * proxy_weights
        )
        logit = args["sharpness"] * Ref("merit") - args["bias"] * group
        variables = {
            "sensitive": Bernoulli(args["group_prob"]),
            "merit": Normal(),
            ct.FEATURE: Normal(mean=mean, std=0.5, shape=(size,)),
            ct.TARGET: Bernoulli(Sigmoid()(logit)),
            "merit_prob": Sigmoid()(args["sharpness"] * Ref("merit")),
        }
        return variables, [ct.FEATURE, "sensitive", ct.TARGET, "merit_prob"]
