r"""Contain the anomaly detection, ranking, survival and recommendation
datasets."""

from __future__ import annotations

__all__ = ["Anomaly", "Interactions", "Ranking", "Survival"]

import math
from typing import TYPE_CHECKING

import torch
from coola.random import make_torch_generator
from coola.validation import (
    validate_finite,
    validate_ge,
    validate_gt,
    validate_int,
    validate_number,
    validate_range,
)
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import Constant, Ref
from startorch.datasets.base import DatasetModel, add_noise
from startorch.laws import Bernoulli, Exponential, Integer, Normal, Uniform
from startorch.ops import (
    Cast,
    Clamp,
    Exp,
    Floor,
    LessEqual,
    Lookup,
    Ndtr,
    Pow,
    Stack,
    Sum,
    Where,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class Anomaly(DatasetModel):
    r"""Implement an anomaly detection dataset: the normal examples are
    close to a subspace, and the anomalies are uniform.

    Args:
        feature_size: The number of features, at least 1.
        latent_size: The dimension of the subspace, at least 1.
        rate: The probability of an anomaly.
        scale: The anomalies are uniform in ``[-scale, scale)``.
        seed: The seed of the subspace.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import Anomaly
    >>> Anomaly(seed=1).sample(4, rng=1)["feature"].shape
    torch.Size([4, 10])

    ```
    """

    def __init__(
        self,
        *,
        feature_size: int = 10,
        latent_size: int = 2,
        rate: float = 0.05,
        scale: float = 3.0,
        seed: int,
    ) -> None:
        for name, value in (("feature_size", feature_size), ("latent_size", latent_size)):
            validate_int(value, name=name)
            validate_ge(value, 1, name=name)
        validate_number(rate, name="rate")
        validate_range(rate, 0.0, 1.0, name="rate")
        validate_finite(scale, name="scale")
        validate_gt(scale, 0, name="scale")
        validate_int(seed, name="seed")
        super().__init__(
            feature_size=int(feature_size),
            latent_size=int(latent_size),
            rate=float(rate),
            scale=float(scale),
            seed=int(seed),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        feature_size, latent_size = self._args["feature_size"], self._args["latent_size"]
        scale = self._args["scale"]
        factors = torch.randn(
            latent_size,
            feature_size,
            generator=make_torch_generator(self._args["seed"]),
            device="cpu",
        ) / math.sqrt(latent_size)
        variables = {
            ct.TARGET: Bernoulli(self._args["rate"]),
            "latent": Normal(shape=(latent_size,)),
            "normal": add_noise(Ref("latent") @ Constant(factors), 0.1, (feature_size,)),
            ct.FEATURE: Where()(ct.TARGET, Uniform(-scale, scale, shape=(feature_size,)), "normal"),
        }
        return variables, [ct.TARGET, ct.FEATURE]


class Interactions(DatasetModel):
    r"""Implement the ratings of items by users: the rating is the scalar
    product of the factors of the user and of the item, plus a noise.

    Args:
        num_users: The number of users, at least 1.
        num_items: The number of items, at least 1.
        num_factors: The number of factors, at least 1.
        noise_std: The standard deviation of the noise of the rating.
        seed: The seed of the factors.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import Interactions
    >>> sorted(Interactions(seed=1).sample(4, rng=1))
    ['item', 'target', 'user']

    ```
    """

    def __init__(
        self,
        *,
        num_users: int = 1000,
        num_items: int = 500,
        num_factors: int = 8,
        noise_std: float = 0.1,
        seed: int,
    ) -> None:
        for name, value in (
            ("num_users", num_users),
            ("num_items", num_items),
            ("num_factors", num_factors),
        ):
            validate_int(value, name=name)
            validate_ge(value, 1, name=name)
        validate_finite(noise_std, name="noise_std")
        validate_ge(noise_std, 0, name="noise_std")
        validate_int(seed, name="seed")
        super().__init__(
            num_users=int(num_users),
            num_items=int(num_items),
            num_factors=int(num_factors),
            noise_std=float(noise_std),
            seed=int(seed),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_factors = self._args["num_factors"]
        generator = make_torch_generator(self._args["seed"])
        user_factors = torch.randn(
            self._args["num_users"], num_factors, generator=generator, device="cpu"
        ) / math.sqrt(num_factors)
        item_factors = torch.randn(
            self._args["num_items"], num_factors, generator=generator, device="cpu"
        )
        rating = Sum()(
            Lookup(user_factors)(Stack()(ct.USER)) * Lookup(item_factors)(Stack()(ct.ITEM))
        )
        variables = {
            ct.USER: Integer(0, self._args["num_users"]),
            ct.ITEM: Integer(0, self._args["num_items"]),
            ct.TARGET: add_noise(rating, self._args["noise_std"]),
        }
        return variables, [ct.USER, ct.ITEM, ct.TARGET]


class Ranking(DatasetModel):
    r"""Implement a learning to rank dataset: each item of an example has
    features and a relevance level.

    Args:
        num_items: The number of items of an example, at least 1.
        feature_size: The number of features of an item, at least 1.
        num_levels: The number of relevance levels, at least 2.
        noise_std: The standard deviation of the noise of the score.
        seed: The seed of the weights of the score.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import Ranking
    >>> Ranking(seed=1).sample(4, rng=1)["feature"].shape
    torch.Size([4, 10, 5])

    ```
    """

    def __init__(
        self,
        *,
        num_items: int = 10,
        feature_size: int = 5,
        num_levels: int = 5,
        noise_std: float = 0.1,
        seed: int,
    ) -> None:
        for name, value, low in (
            ("num_items", num_items, 1),
            ("feature_size", feature_size, 1),
            ("num_levels", num_levels, 2),
        ):
            validate_int(value, name=name)
            validate_ge(value, low, name=name)
        validate_finite(noise_std, name="noise_std")
        validate_ge(noise_std, 0, name="noise_std")
        validate_int(seed, name="seed")
        super().__init__(
            num_items=int(num_items),
            feature_size=int(feature_size),
            num_levels=int(num_levels),
            noise_std=float(noise_std),
            seed=int(seed),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_items, feature_size = self._args["num_items"], self._args["feature_size"]
        num_levels, noise_std = self._args["num_levels"], self._args["noise_std"]
        weights = torch.randn(
            feature_size, generator=make_torch_generator(self._args["seed"]), device="cpu"
        )
        score = add_noise(
            Ref(ct.FEATURE) @ Constant(weights / weights.norm()), noise_std, (num_items,)
        )
        # the probability of a lower score
        rank = Ndtr()(score / math.hypot(1.0, noise_std))
        level = Clamp(max_value=num_levels - 1)(Floor()(rank * float(num_levels)))
        variables = {
            ct.FEATURE: Normal(shape=(num_items, feature_size)),
            ct.TARGET: Cast("long", num_categories=num_levels)(level),
        }
        return variables, [ct.TARGET, ct.FEATURE]


class Survival(DatasetModel):
    r"""Implement a survival dataset with a Weibull proportional hazards
    model and exponential censoring.

    The batch has the keys ``'feature'``, ``'time'`` and ``'event'``,
    which is 0 if the time is censored.

    Args:
        feature_size: The number of features, at least 1.
        shape: The shape of the Weibull law, greater than 0.
        scale: The scale of the Weibull law, greater than 0.
        censoring_scale: The mean censoring time, or ``None`` for no
            censoring.
        seed: The seed of the coefficients.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import Survival
    >>> sorted(Survival(seed=1).sample(4, rng=1))
    ['event', 'feature', 'time']

    ```
    """

    def __init__(
        self,
        *,
        feature_size: int = 5,
        shape: float = 1.0,
        scale: float = 1.0,
        censoring_scale: float | None = 1.0,
        seed: int,
    ) -> None:
        validate_int(feature_size, name="feature_size")
        validate_ge(feature_size, 1, name="feature_size")
        for name, value in (("shape", shape), ("scale", scale)):
            validate_finite(value, name=name)
            validate_gt(value, 0, name=name)
        if censoring_scale is not None:
            validate_finite(censoring_scale, name="censoring_scale")
            validate_gt(censoring_scale, 0, name="censoring_scale")
            censoring_scale = float(censoring_scale)
        validate_int(seed, name="seed")
        super().__init__(
            feature_size=int(feature_size),
            shape=float(shape),
            scale=float(scale),
            censoring_scale=censoring_scale,
            seed=int(seed),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        feature_size = self._args["feature_size"]
        censoring_scale = self._args["censoring_scale"]
        coefficients = torch.randn(
            feature_size, generator=make_torch_generator(self._args["seed"]), device="cpu"
        ) / math.sqrt(feature_size)
        risk = Ref(ct.FEATURE) @ Constant(coefficients)
        hazard = Exponential() * Exp()(-risk)
        variables = {
            ct.FEATURE: Normal(shape=(feature_size,)),
            "event_time": self._args["scale"] * Pow(1.0 / self._args["shape"])(hazard),
        }
        if censoring_scale is None:
            variables[ct.TIME] = Ref("event_time")
            variables[ct.EVENT] = LessEqual()("event_time", "event_time")
        else:
            variables["censoring"] = censoring_scale * Exponential()
            variables[ct.EVENT] = LessEqual()("event_time", "censoring")
            variables[ct.TIME] = Where()(ct.EVENT, "event_time", "censoring")
        return variables, [ct.FEATURE, ct.TIME, ct.EVENT]
