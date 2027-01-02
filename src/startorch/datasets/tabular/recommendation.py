r"""Contain the logs of a recommender with exposure bias."""

from __future__ import annotations

__all__ = ["recommender_logs"]


from coola.validation import validate_finite, validate_ge, validate_int

from startorch import constants as ct
from startorch.core.expr import Ref, shared
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.laws import Bernoulli, Categorical, Integer, Normal
from startorch.ops import ReadRow, Sigmoid, Softmax


@recipe(difficulty=("exposure_bias",), budget_ms=5.0)
def recommender_logs(
    *,
    num_users: int = 100,
    num_items: int = 50,
    num_factors: int = 4,
    exposure_bias: float = 1.0,
    popularity_std: float = 1.0,
) -> Model:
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
    shared by the examples.

    Args:
        num_users: The number of users, at least 1.
        num_items: The number of items, at least 1.
        num_factors: The number of factors, at least 1.
        exposure_bias: How much the recommender prefers relevant and
            popular items, non-negative. 0 gives a uniform, randomized,
            logging policy.
        popularity_std: The standard deviation of the popularity of the
            items, non-negative.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.tabular import recommender_logs
    >>> batch = recommender_logs().sample(4, rng=1)
    >>> sorted(batch)
    ['item', 'propensity', 'relevance', 'target', 'user']

    ```
    """
    sizes = {"num_users": num_users, "num_items": num_items, "num_factors": num_factors}
    for name, value in sizes.items():
        validate_int(value, name=name)
        validate_ge(value, 1, name=name)
    scales = {"exposure_bias": exposure_bias, "popularity_std": popularity_std}
    for name, value in scales.items():
        validate_finite(value, name=name)
        validate_ge(value, 0, name=name)
    users = Normal(std=num_factors**-0.5, shape=(num_users, num_factors))
    # the items are the columns
    score = Ref("users") @ Normal(shape=(num_factors, num_items))
    popularity = popularity_std * Normal(shape=(1, num_items))
    exposure = Softmax()(exposure_bias * (Ref("score") + popularity))
    variables = {
        "users": shared(users),
        "score": shared(score),
        "relevance_table": shared(Sigmoid()("score")),
        "exposure_table": shared(exposure),
        ct.USER: Integer(0, num_users),
        "user_exposure": ReadRow()(ct.USER, "exposure_table"),
        ct.ITEM: Categorical("user_exposure"),
        "relevance": ReadRow()(ct.ITEM, ReadRow()(ct.USER, "relevance_table")),
        "propensity": ReadRow()(ct.ITEM, "user_exposure"),
        ct.TARGET: Bernoulli(Ref("relevance")),
    }
    return Model(
        variables,
        outputs=[ct.USER, ct.ITEM, ct.TARGET, "propensity", "relevance"],
        roles={
            "target": "target",
            "user": "input",
            "item": "input",
            "propensity": "latent",
            "relevance": "latent",
        },
    )
