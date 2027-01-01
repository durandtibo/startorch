r"""Contain the logs of a recommender with exposure bias."""

from __future__ import annotations

__all__ = ["RecommenderLogs"]

import math
from typing import TYPE_CHECKING

import torch
from coola.random import make_torch_generator
from coola.validation import validate_finite, validate_ge, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.core import Ref
from startorch.datasets.base import DatasetModel
from startorch.laws import Bernoulli, Categorical, Integer
from startorch.ops import Lut

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class RecommenderLogs(DatasetModel):
    r"""Implement the logs of a recommender whose choice of items is
    biased, with the truth that the logs do not show.

    Each example is one impression: a user, drawn uniformly, is shown
    one item, and clicks on it or not. The probability of a click, the
    relevance, is ``sigmoid(u @ v)`` for the factors ``u`` of the user
    and ``v`` of the item. The recommender shows the item ``i`` to the
    user with a probability, the propensity, proportional to
    ``exp(exposure_bias * (u @ v_i + popularity_i))``, so the items that
    are relevant or popular are over-represented in the logs.

    The batch has the keys ``'user'``, ``'item'``, ``'target'`` (1 for a
    click), ``'propensity'`` and ``'relevance'``, of shape
    ``(num_examples,)``. The factors and the popularity of the items are
    drawn from ``seed``.

    Args:
        num_users: The number of users, at least 1.
        num_items: The number of items, at least 1.
        num_factors: The number of factors, at least 1.
        exposure_bias: How much the recommender prefers relevant and
            popular items, non-negative. 0 gives a uniform, randomized,
            logging policy.
        popularity_std: The standard deviation of the popularity of the
            items, non-negative.
        seed: The seed of the factors and of the popularity.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import RecommenderLogs
    >>> batch = RecommenderLogs(seed=1).sample(4, rng=1)
    >>> sorted(batch)
    ['item', 'propensity', 'relevance', 'target', 'user']

    ```
    """

    def __init__(
        self,
        *,
        num_users: int = 100,
        num_items: int = 50,
        num_factors: int = 4,
        exposure_bias: float = 1.0,
        popularity_std: float = 1.0,
        seed: int,
    ) -> None:
        sizes = {"num_users": num_users, "num_items": num_items, "num_factors": num_factors}
        for name, value in sizes.items():
            validate_int(value, name=name)
            validate_ge(value, 1, name=name)
        scales = {"exposure_bias": exposure_bias, "popularity_std": popularity_std}
        for name, value in scales.items():
            validate_finite(value, name=name)
            validate_ge(value, 0, name=name)
        validate_int(seed, name="seed")
        super().__init__(
            **{name: int(value) for name, value in sizes.items()},
            **{name: float(value) for name, value in scales.items()},
            seed=int(seed),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_users, num_items = self._args["num_users"], self._args["num_items"]
        relevance, exposure = self._make_tables()
        # the position of the pair (user, item) in the flattened tables
        pair = Ref(ct.USER) * num_items + Ref(ct.ITEM)
        variables = {
            ct.USER: Integer(0, num_users),
            ct.ITEM: Categorical(Lut(exposure)(ct.USER)),
            "pair": pair,
            "relevance": Lut(relevance.flatten())("pair"),
            "propensity": Lut(exposure.flatten())("pair"),
            ct.TARGET: Bernoulli(Ref("relevance")),
        }
        return variables, [ct.USER, ct.ITEM, ct.TARGET, "propensity", "relevance"]

    def _make_tables(self) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Draw the factors and the popularity, and make the tables of
        the probabilities.

        Returns:
            The probability of a click and the probability of showing
                each item to each user, both of shape
                ``(num_users, num_items)``.
        """
        num_factors = self._args["num_factors"]
        generator = make_torch_generator(self._args["seed"])
        users = torch.randn(
            self._args["num_users"], num_factors, generator=generator, device="cpu"
        ) / math.sqrt(num_factors)
        items = torch.randn(self._args["num_items"], num_factors, generator=generator, device="cpu")
        popularity = self._args["popularity_std"] * torch.randn(
            self._args["num_items"], generator=generator, device="cpu"
        )
        score = users @ items.T
        exposure = (self._args["exposure_bias"] * (score + popularity)).softmax(dim=1)
        return score.sigmoid(), exposure
