r"""Contain the datasets of curves and surfaces."""

from __future__ import annotations

__all__ = [
    "circles_classification",
    "moons_classification",
    "s_curve",
    "spirals_classification",
    "swiss_roll",
]

import math
from functools import partial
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

from startorch import constants as ct
from startorch.core.expr import Constant, Ref
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.datasets.base import add_noise
from startorch.laws import Bernoulli, Integer, Uniform
from startorch.ops import Abs, Cos, Div, Lookup, Select, Sin, Stack
from startorch.utils.validation import validate_noise_std

if TYPE_CHECKING:
    from collections.abc import Callable

    from startorch.core.expr import Expr


def _define_two_curves(
    make_point: Callable[[Expr, Expr], tuple[Expr, Expr]], *, noise_std: float, ratio: float
) -> Model:
    r"""Make the classification of the points of two curves, with 2
    features.

    The class of a point is 0 with the probability ``ratio``, and its
    position on the curve of its class is uniform.

    Args:
        make_point: The function that makes the coordinates of a point
            from its class and its position.
        noise_std: The standard deviation of the noise of the features.
        ratio: The probability of the class 0.

    Returns:
        The model.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.
    """
    validate_number(ratio, name="ratio")
    validate_range(ratio, 0.0, 1.0, name="ratio")
    noise_std = validate_noise_std(noise_std)
    first, second = make_point(Ref(ct.TARGET), Ref("position"))
    variables = {
        ct.TARGET: Bernoulli(1.0 - float(ratio)),
        "position": Uniform(),
        ct.FEATURE: add_noise(Stack()(first, second), noise_std, (2,)),
    }
    return Model(
        variables,
        outputs=[ct.TARGET, ct.FEATURE],
        roles={ct.FEATURE: "input", ct.TARGET: "target"},
    )


@recipe(difficulty=("noise_std", "factor"), budget_ms=5.0)
def circles_classification(
    *, noise_std: float = 0.0, factor: float = 0.8, ratio: float = 0.5
) -> Model:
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

    >>> from startorch.datasets.tabular import circles_classification
    >>> circles_classification().sample(4, rng=1)["feature"].shape
    torch.Size([4, 2])

    ```
    """
    validate_number(factor, name="factor")
    validate_range(factor, 0.0, 1.0, high_inclusive=False, name="factor")
    make_point = partial(_make_circle_point, factor=float(factor))
    return _define_two_curves(make_point, noise_std=noise_std, ratio=ratio)


def _make_circle_point(target: Expr, position: Expr, *, factor: float) -> tuple[Expr, Expr]:
    r"""Make the coordinates of a point of ``circles_classification``.

    Args:
        target: The class of the point, 0 or 1.
        position: The position on the curve, in ``[0, 1)``.
        factor: The radius of the inner circle.

    Returns:
        The two coordinates.
    """
    radius = 1.0 + (factor - 1.0) * target
    angle = 2.0 * math.pi * position
    return radius * Cos()(angle), radius * Sin()(angle)


@recipe(difficulty=("noise_std",), budget_ms=5.0)
def moons_classification(*, noise_std: float = 0.0, ratio: float = 0.5) -> Model:
    r"""Implement the classification of two interleaved half circles.

    Args:
        noise_std: The standard deviation of the noise of the features.
        ratio: The probability of the class 0.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import moons_classification
    >>> moons_classification().sample(4, rng=1)["feature"].shape
    torch.Size([4, 2])

    ```
    """
    return _define_two_curves(_make_moon_point, noise_std=noise_std, ratio=ratio)


def _make_moon_point(target: Expr, position: Expr) -> tuple[Expr, Expr]:
    r"""Make the coordinates of a point of ``moons_classification``.

    Args:
        target: The class of the point, 0 or 1.
        position: The position on the curve, in ``[0, 1)``.

    Returns:
        The two coordinates.
    """
    angle = math.pi * position
    sign = 1.0 - 2.0 * target
    return sign * Cos()(angle) + target, sign * Sin()(angle) + 0.5 * target


@recipe(difficulty=("noise_std", "num_turns"), budget_ms=5.0)
def spirals_classification(
    *, noise_std: float = 0.0, num_turns: float = 1.5, ratio: float = 0.5
) -> Model:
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

    >>> from startorch.datasets.tabular import spirals_classification
    >>> spirals_classification().sample(4, rng=1)["feature"].shape
    torch.Size([4, 2])

    ```
    """
    validate_finite(num_turns, name="num_turns")
    validate_gt(num_turns, 0, name="num_turns")
    make_point = partial(_make_spiral_point, num_turns=float(num_turns))
    return _define_two_curves(make_point, noise_std=noise_std, ratio=ratio)


def _make_spiral_point(target: Expr, position: Expr, *, num_turns: float) -> tuple[Expr, Expr]:
    r"""Make the coordinates of a point of ``spirals_classification``.

    Args:
        target: The class of the point, 0 or 1.
        position: The position on the curve, in ``[0, 1)``.
        num_turns: The number of turns of a spiral.

    Returns:
        The two coordinates.
    """
    angle = position * (2.0 * math.pi * num_turns)
    radius = (1.0 - 2.0 * target) * position
    return radius * Cos()(angle), radius * Sin()(angle)


@recipe(difficulty=("noise_std",), budget_ms=5.0, no_density={"feature": "a variable is not a law"})
def s_curve(*, noise_std: float = 0.0) -> Model:
    r"""Implement the S-curve surface, with 3 features.

    The target is the position along the curve.

    Args:
        noise_std: The standard deviation of the noise of the features.

    Raises:
        TypeError: if ``noise_std`` is not a number.
        ValueError: if ``noise_std`` is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import s_curve
    >>> s_curve().sample(4, rng=1)["feature"].shape
    torch.Size([4, 3])

    ```
    """
    noise_std = validate_noise_std(noise_std)
    target = Ref(ct.TARGET)
    # the sign of the position, which is never exactly 0 in practice
    sign = Div()(target, Abs()(target) + torch.finfo(torch.float32).tiny)
    features = Stack()(Sin()(target), 2.0 * Uniform(), sign * (Cos()(target) - 1.0))
    variables = {
        ct.TARGET: 3.0 * math.pi * (Uniform() - 0.5),
        ct.FEATURE: add_noise(features, noise_std, (3,)),
    }
    return Model(
        variables, outputs=[ct.TARGET, ct.FEATURE], roles={"target": "target", "feature": "input"}
    )


@recipe(difficulty=("noise_std",), budget_ms=5.0, no_density={"feature": "a variable is not a law"})
def swiss_roll(*, noise_std: float = 0.0, spin: float | None = None, hole: bool = False) -> Model:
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

    >>> from startorch.datasets.tabular import swiss_roll
    >>> swiss_roll().sample(4, rng=1)["feature"].shape
    torch.Size([4, 3])

    ```
    """
    noise_std = validate_noise_std(noise_std)
    validate_isinstance(hole, bool, name="hole")
    if spin is not None:
        validate_finite(spin, name="spin")
        validate_ge(spin, 1e-10, name="spin")
        if hole:
            msg = "`spin` cannot be given if `hole` is True: the hole has a fixed shape"
            raise ValueError(msg)
        spin = float(spin)
    variables: dict[str, object] = {}
    if hole:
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
        spin = 1.5 if spin is None else spin
        variables[ct.TARGET] = (2.0 * Uniform() + 1.0) * (spin * math.pi)
        height = 21.0 * Uniform()
    target = Ref(ct.TARGET)
    features = Stack()(target * Cos()(target), height, target * Sin()(target))
    variables[ct.FEATURE] = add_noise(features, noise_std, (3,))
    return Model(
        variables, outputs=[ct.TARGET, ct.FEATURE], roles={"target": "target", "feature": "input"}
    )
