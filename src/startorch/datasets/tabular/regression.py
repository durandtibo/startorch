r"""Contain the regression datasets."""

from __future__ import annotations

__all__ = [
    "friedman1_regression",
    "friedman2_regression",
    "friedman3_regression",
    "linear_regression",
    "make_uniform_linear_regression",
    "sparse_uncorrelated",
]

import math
from typing import TYPE_CHECKING

import torch
from coola.validation import validate_finite, validate_ge, validate_int

from startorch import constants as ct
from startorch.core.expr import Constant, Ref
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.stream import Stream
from startorch.datasets.base import add_noise
from startorch.laws import Normal, Uniform
from startorch.ops import Atan, Clamp, Select, Sin, Sqrt
from startorch.utils.number import to_python_number
from startorch.utils.tensor import to_data_tensor
from startorch.utils.validation import validate_all_finite, validate_ndim, validate_noise_std

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from startorch.core.expr import Expr


@recipe(difficulty=("noise_std",), budget_ms=5.0, example={"weights": [1.0, 2.0]})
def linear_regression(
    *,
    weights: torch.Tensor | Sequence[float],
    bias: float = 0.0,
    noise_std: float = 0.0,
) -> Model:
    r"""Implement a linear regression dataset:
    ``target = feature @ weights + bias + noise``, with standard Normal
    features.

    The batch has the keys ``'target'`` and ``'feature'``.

    Args:
        weights: The weights, of shape ``(feature_size,)``.
        bias: The bias.
        noise_std: The standard deviation of the noise of the target.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import linear_regression
    >>> batch = linear_regression(weights=[1.0, 2.0]).sample(4, rng=1)
    >>> batch["feature"].shape
    torch.Size([4, 2])

    ```
    """
    weights = to_data_tensor(weights).clone()
    validate_ndim(weights, 1, "weights")
    validate_all_finite(weights, "weights")
    bias = to_python_number(bias)
    validate_finite(bias, name="bias")
    noise_std = validate_noise_std(noise_std)
    weights = weights.to(torch.get_default_dtype())
    target = Ref(ct.FEATURE) @ Constant(weights) + float(bias)
    variables = {
        ct.FEATURE: Normal(shape=(len(weights),)),
        ct.TARGET: add_noise(target, noise_std),
    }
    return Model(
        variables, outputs=[ct.TARGET, ct.FEATURE], roles={"target": "target", "feature": "input"}
    )


def make_uniform_linear_regression(
    *,
    feature_size: int = 100,
    informative_feature_size: int | None = None,
    bias: float = 0.0,
    noise_std: float = 0.0,
    random_seed: int,
) -> Model:
    r"""Make a linear regression whose informative weights are uniform in
    ``[0, 100)`` and at random positions. The other weights are 0.

    Args:
        feature_size: The number of features, at least 1.
        informative_feature_size: The number of informative features.
            ``None`` means ``min(10, feature_size)``.
        bias: The bias.
        noise_std: The standard deviation of the noise of the target.
        random_seed: The seed of the weights.

    Returns:
        The dataset.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import make_uniform_linear_regression
    >>> model = make_uniform_linear_regression(feature_size=20, random_seed=1)
    >>> model.sample(4, rng=1)["feature"].shape
    torch.Size([4, 20])

    ```
    """
    validate_int(feature_size, name="feature_size")
    validate_ge(feature_size, 1, name="feature_size")
    if informative_feature_size is None:
        informative_feature_size = min(10, feature_size)
    validate_int(informative_feature_size, name="informative_feature_size")
    validate_ge(informative_feature_size, 0, name="informative_feature_size")
    if informative_feature_size > feature_size:
        msg = (
            f"`informative_feature_size` ({informative_feature_size}) has to be lower or equal "
            f"to `feature_size` ({feature_size})"
        )
        raise ValueError(msg)
    validate_int(random_seed, name="random_seed")
    keys = Stream(random_seed).child("weights").keys()
    weights = torch.zeros(feature_size, device="cpu")
    weights[:informative_feature_size] = 100 * keys.uniform((informative_feature_size,))
    weights = weights[keys.uniform((feature_size,), dtype=torch.float64).argsort()]
    return linear_regression(weights=weights, bias=bias, noise_std=noise_std)


def _define_regression(
    make: Callable[[int], tuple[Expr, Expr]],
    *,
    feature_size: int,
    min_feature_size: int,
    noise_std: float,
) -> Model:
    r"""Make a regression model with a given number of features.

    Args:
        make: The function that makes the expressions of the features and
            of the target without noise, from the number of features.
        feature_size: The number of features.
        min_feature_size: The minimum number of features.
        noise_std: The standard deviation of the noise of the target.

    Returns:
        The model.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.
    """
    validate_int(feature_size, name="feature_size")
    validate_ge(feature_size, min_feature_size, name="feature_size")
    noise_std = validate_noise_std(noise_std)
    feature, target = make(int(feature_size))
    variables = {ct.FEATURE: feature, ct.TARGET: add_noise(target, noise_std)}
    return Model(
        variables,
        outputs=[ct.TARGET, ct.FEATURE],
        roles={ct.FEATURE: "input", ct.TARGET: "target"},
    )


@recipe(difficulty=("noise_std",), budget_ms=5.0)
def friedman1_regression(*, feature_size: int = 10, noise_std: float = 0.0) -> Model:
    r"""Implement the Friedman #1 regression dataset:
    ``10 sin(pi x0 x1) + 20 (x2 - 0.5)^2 + 10 x3 + 5 x4``, with features
    uniform in ``[0, 1)``.

    Args:
        feature_size: The number of features, at least 5.
        noise_std: The standard deviation of the noise of the target.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import friedman1_regression
    >>> friedman1_regression().sample(4, rng=1)["feature"].shape
    torch.Size([4, 10])

    ```
    """
    return _define_regression(
        _make_friedman1, feature_size=feature_size, min_feature_size=5, noise_std=noise_std
    )


def _make_friedman1(feature_size: int) -> tuple[Expr, Expr]:
    r"""Make the expressions of the features and of the target of
    ``friedman1_regression``.

    Args:
        feature_size: The number of features.

    Returns:
        The expressions of the features and of the target without
            noise, which reads the variable of the features.
    """
    x0, x1, x2, x3, x4 = (Select(i)(ct.FEATURE) for i in range(5))
    target = 10.0 * Sin()(math.pi * x0 * x1) + 20.0 * (x2 - 0.5) ** 2 + 10.0 * x3 + 5.0 * x4
    return Uniform(shape=(feature_size,)), target


@recipe(difficulty=("noise_std",), budget_ms=5.0)
def friedman2_regression(*, feature_size: int = 4, noise_std: float = 0.0) -> Model:
    r"""Implement the Friedman #2 regression dataset:
    ``sqrt(x0^2 + (x1 x2 - 1 / (x1 x3))^2)``.

    Args:
        feature_size: The number of features, at least 4.
        noise_std: The standard deviation of the noise of the target.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import friedman2_regression
    >>> friedman2_regression().sample(4, rng=1)["feature"].shape
    torch.Size([4, 4])

    ```
    """
    return _define_regression(
        _make_friedman2, feature_size=feature_size, min_feature_size=4, noise_std=noise_std
    )


def _make_friedman2(feature_size: int) -> tuple[Expr, Expr]:
    r"""Make the expressions of the features and of the target of
    ``friedman2_regression``.

    Args:
        feature_size: The number of features.

    Returns:
        The expressions of the features and of the target without
            noise, which reads the variable of the features.
    """
    x0, x1, x2, x3 = (Select(i)(ct.FEATURE) for i in range(4))
    target = Sqrt()(x0**2 + (x1 * x2 - 1.0 / (x1 * x3)) ** 2)
    return _friedman_features(feature_size), target


@recipe(difficulty=("noise_std",), budget_ms=5.0)
def friedman3_regression(*, feature_size: int = 4, noise_std: float = 0.0) -> Model:
    r"""Implement the Friedman #3 regression dataset:
    ``arctan((x1 x2 - 1 / (x1 x3)) / x0)``.

    Args:
        feature_size: The number of features, at least 4.
        noise_std: The standard deviation of the noise of the target.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import friedman3_regression
    >>> friedman3_regression().sample(4, rng=1)["feature"].shape
    torch.Size([4, 4])

    ```
    """
    return _define_regression(
        _make_friedman3, feature_size=feature_size, min_feature_size=4, noise_std=noise_std
    )


def _make_friedman3(feature_size: int) -> tuple[Expr, Expr]:
    r"""Make the expressions of the features and of the target of
    ``friedman3_regression``.

    Args:
        feature_size: The number of features.

    Returns:
        The expressions of the features and of the target without
            noise, which reads the variable of the features.
    """
    x0, x1, x2, x3 = (Select(i)(ct.FEATURE) for i in range(4))
    x0 = Clamp(min_value=torch.finfo(torch.float32).tiny)(x0)
    target = Atan()((x1 * x2 - 1.0 / (x1 * x3)) / x0)
    return _friedman_features(feature_size), target


@recipe(difficulty=("feature_size", "noise_std"), budget_ms=5.0)
def sparse_uncorrelated(*, feature_size: int = 4, noise_std: float = 0.0) -> Model:
    r"""Implement a regression whose target depends on 4 of the standard
    Normal features: ``x0 + 2 x1 - 2 x2 - 1.5 x3``.

    Args:
        feature_size: The number of features, at least 4.
        noise_std: The standard deviation of the noise of the target.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import sparse_uncorrelated
    >>> sparse_uncorrelated().sample(4, rng=1)["feature"].shape
    torch.Size([4, 4])

    ```
    """
    return _define_regression(
        _make_sparse_uncorrelated,
        feature_size=feature_size,
        min_feature_size=4,
        noise_std=noise_std,
    )


def _make_sparse_uncorrelated(feature_size: int) -> tuple[Expr, Expr]:
    r"""Make the expressions of the features and of the target of
    ``sparse_uncorrelated``.

    Args:
        feature_size: The number of features.

    Returns:
        The expressions of the features and of the target without
            noise, which reads the variable of the features.
    """
    weights = torch.zeros(feature_size, device="cpu")
    weights[:4] = torch.tensor([1.0, 2.0, -2.0, -1.5], device="cpu")
    return Normal(shape=(feature_size,)), Ref(ct.FEATURE) @ Constant(weights)


def _friedman_features(feature_size: int) -> Expr:
    r"""Make the expression of the features of the Friedman #2 and #3
    datasets.

    The first four features are uniform in ``[0, 100)``,
    ``[40 pi, 560 pi)``, ``[0, 1)`` and ``[1, 11)``, the others in
    ``[0, 1)``.

    Args:
        feature_size: The number of features, at least 4.

    Returns:
        The expression.
    """
    low = torch.zeros(feature_size, device="cpu")
    width = torch.ones(feature_size, device="cpu")
    low[1], low[3] = 40 * math.pi, 1.0
    width[0], width[1], width[3] = 100.0, 520 * math.pi, 10.0
    return Constant(low) + Constant(width) * Uniform(shape=(feature_size,))
