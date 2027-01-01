r"""Contain the datasets of curves and surfaces."""

from __future__ import annotations

__all__ = [
    "CirclesClassification",
    "MoonsClassification",
    "SCurve",
    "SpiralsClassification",
    "SwissRoll",
]

import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
from coola.validation import (
    validate_finite,
    validate_ge,
    validate_gt,
    validate_isinstance,
    validate_number,
    validate_range,
)
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import Constant, Ref
from startorch.datasets.base import DatasetModel, add_noise
from startorch.laws import Bernoulli, Integer, Uniform
from startorch.ops import Abs, Cos, Div, Lookup, Select, Sin, Stack
from startorch.utils.validation import validate_noise_std

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core.expr import Expr


class _TwoCurvesClassification(DatasetModel, ABC):
    r"""Define the base class of the classifications of the points of two
    curves, with 2 features.

    The class of a point is 0 with the probability ``ratio``, and its
    position on the curve of its class is uniform.

    Args:
        noise_std: The standard deviation of the noise of the features.
        ratio: The probability of the class 0.
        args: The arguments of the child class.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.
    """

    def __init__(self, *, noise_std: float, ratio: float, **args: object) -> None:
        validate_number(ratio, name="ratio")
        validate_range(ratio, 0.0, 1.0, name="ratio")
        super().__init__(noise_std=validate_noise_std(noise_std), ratio=float(ratio), **args)

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        first, second = self._make_point(Ref(ct.TARGET), Ref("position"))
        variables = {
            ct.TARGET: Bernoulli(1.0 - self._args["ratio"]),
            "position": Uniform(),
            ct.FEATURE: add_noise(Stack()(first, second), self._args["noise_std"], (2,)),
        }
        return variables, [ct.TARGET, ct.FEATURE]

    @abstractmethod
    def _make_point(self, target: Expr, position: Expr) -> tuple[Expr, Expr]:
        r"""Make the coordinates of a point.

        Args:
            target: The class of the point, 0 or 1.
            position: The position on the curve, in ``[0, 1)``.

        Returns:
            The two coordinates.
        """


class CirclesClassification(_TwoCurvesClassification):
    r"""Implement the classification of two concentric circles, of radius
    1 (class 0) and ``factor`` (class 1).

    Args:
        noise_std: The standard deviation of the noise of the features.
        factor: The radius of the inner circle, in ``[0, 1)``.
        ratio: The probability of the class 0.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import CirclesClassification
    >>> CirclesClassification().sample(4, rng=1)["feature"].shape
    torch.Size([4, 2])

    ```
    """

    def __init__(self, *, noise_std: float = 0.0, factor: float = 0.8, ratio: float = 0.5) -> None:
        validate_number(factor, name="factor")
        validate_range(factor, 0.0, 1.0, high_inclusive=False, name="factor")
        super().__init__(noise_std=noise_std, ratio=ratio, factor=float(factor))

    @override
    def _make_point(self, target: Expr, position: Expr) -> tuple[Expr, Expr]:
        radius = 1.0 + (self._args["factor"] - 1.0) * target
        angle = 2.0 * math.pi * position
        return radius * Cos()(angle), radius * Sin()(angle)


class MoonsClassification(_TwoCurvesClassification):
    r"""Implement the classification of two interleaved half circles.

    Args:
        noise_std: The standard deviation of the noise of the features.
        ratio: The probability of the class 0.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import MoonsClassification
    >>> MoonsClassification().sample(4, rng=1)["feature"].shape
    torch.Size([4, 2])

    ```
    """

    def __init__(self, *, noise_std: float = 0.0, ratio: float = 0.5) -> None:
        super().__init__(noise_std=noise_std, ratio=ratio)

    @override
    def _make_point(self, target: Expr, position: Expr) -> tuple[Expr, Expr]:
        angle = math.pi * position
        sign = 1.0 - 2.0 * target
        return sign * Cos()(angle) + target, sign * Sin()(angle) + 0.5 * target


class SpiralsClassification(_TwoCurvesClassification):
    r"""Implement the classification of two interleaved spirals.

    Args:
        noise_std: The standard deviation of the noise of the features.
        num_turns: The number of turns of a spiral, greater than 0.
        ratio: The probability of the class 0.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import SpiralsClassification
    >>> SpiralsClassification().sample(4, rng=1)["feature"].shape
    torch.Size([4, 2])

    ```
    """

    def __init__(
        self, *, noise_std: float = 0.0, num_turns: float = 1.5, ratio: float = 0.5
    ) -> None:
        validate_finite(num_turns, name="num_turns")
        validate_gt(num_turns, 0, name="num_turns")
        super().__init__(noise_std=noise_std, ratio=ratio, num_turns=float(num_turns))

    @override
    def _make_point(self, target: Expr, position: Expr) -> tuple[Expr, Expr]:
        angle = position * (2.0 * math.pi * self._args["num_turns"])
        radius = (1.0 - 2.0 * target) * position
        return radius * Cos()(angle), radius * Sin()(angle)


class SCurve(DatasetModel):
    r"""Implement the S-curve surface, with 3 features.

    The target is the position along the curve.

    Args:
        noise_std: The standard deviation of the noise of the features.

    Raises:
        TypeError: if ``noise_std`` is not a number.
        ValueError: if ``noise_std`` is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import SCurve
    >>> SCurve().sample(4, rng=1)["feature"].shape
    torch.Size([4, 3])

    ```
    """

    def __init__(self, *, noise_std: float = 0.0) -> None:
        super().__init__(noise_std=validate_noise_std(noise_std))

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        target = Ref(ct.TARGET)
        # the sign of the position, which is never exactly 0 in practice
        sign = Div()(target, Abs()(target) + torch.finfo(torch.float32).tiny)
        features = Stack()(Sin()(target), 2.0 * Uniform(), sign * (Cos()(target) - 1.0))
        variables = {
            ct.TARGET: 3.0 * math.pi * (Uniform() - 0.5),
            ct.FEATURE: add_noise(features, self._args["noise_std"], (3,)),
        }
        return variables, [ct.TARGET, ct.FEATURE]


class SwissRoll(DatasetModel):
    r"""Implement the swiss roll surface, with 3 features.

    The target is the position along the roll.

    Args:
        noise_std: The standard deviation of the noise of the features.
        spin: The number of half turns of the roll, ``1.5`` by default.
        hole: If ``True``, the roll has a hole.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid, or ``spin`` is given
            with a hole.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import SwissRoll
    >>> SwissRoll().sample(4, rng=1)["feature"].shape
    torch.Size([4, 3])

    ```
    """

    def __init__(
        self, *, noise_std: float = 0.0, spin: float | None = None, hole: bool = False
    ) -> None:
        noise_std = validate_noise_std(noise_std)
        validate_isinstance(hole, bool, name="hole")
        if spin is not None:
            validate_finite(spin, name="spin")
            validate_ge(spin, 1e-10, name="spin")
            if hole:
                msg = "`spin` cannot be given if `hole` is True: the hole has a fixed shape"
                raise ValueError(msg)
            spin = float(spin)
        super().__init__(noise_std=noise_std, spin=spin, hole=hole)

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        variables: dict[str, object] = {}
        if self._args["hole"]:
            # the 8 squares around the hole
            corners = torch.tensor(
                [
                    [math.pi * (1.5 + i), j * 7]
                    for i in range(3)
                    for j in range(3)
                    if (i != 1 or j != 1)
                ],
                device="cpu",
            )
            size = torch.tensor([math.pi, 7.0], device="cpu")
            variables["corner"] = Integer(0, len(corners))
            variables["point"] = Lookup(corners)(Stack()("corner")) + Constant(size) * Uniform(
                shape=(2,)
            )
            variables[ct.TARGET] = Select(0)("point")
            height = Select(1)("point")
        else:
            spin = 1.5 if self._args["spin"] is None else self._args["spin"]
            variables[ct.TARGET] = (2.0 * Uniform() + 1.0) * (spin * math.pi)
            height = 21.0 * Uniform()
        target = Ref(ct.TARGET)
        features = Stack()(target * Cos()(target), height, target * Sin()(target))
        variables[ct.FEATURE] = add_noise(features, self._args["noise_std"], (3,))
        return variables, [ct.TARGET, ct.FEATURE]
