r"""Contain the tables of users, items and events."""

from __future__ import annotations

__all__ = ["user_item_events"]

import math

from coola.validation import validate_finite, validate_ge, validate_int

from startorch import constants as ct
from startorch.core.expr import Ref, shared
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.datasets.base import add_noise
from startorch.laws import Integer, Normal
from startorch.ops import Sum, TakeRows


@recipe(difficulty=("num_items", "noise_std"), budget_ms=10.0, defaults={"event": 100})
def user_item_events(
    *,
    num_users: int = 20,
    num_items: int = 10,
    num_factors: int = 2,
    feature_size: int = 4,
    noise_std: float = 0.1,
) -> Model:
    r"""Implement a relational dataset of three tables: users, items and
    events, where each event links a user and an item by foreign keys.

    Each example is its own database. Users and items have latent
    factors, drawn from a standard Normal law, and observed features,
    linear functions of the factors plus a noise. An event draws a user
    and an item uniformly, and its rating is the scalar product of their
    factors divided by ``sqrt(num_factors)``, plus a noise. So the
    factors are the only link between the tables.

    The events are the axis ``'event'``, whose size is given to
    ``sample``. The batch has the keys ``'user_feature'``, of shape
    ``(num_examples, num_users, feature_size)``, ``'item_feature'``, of
    shape ``(num_examples, num_items, feature_size)``, ``'user'`` and
    ``'item'``, the foreign keys of the events, and ``'target'``, their
    ratings, of shape ``(num_examples, events)``, then the truth,
    ``'user_factor'`` and ``'item_factor'``, of shape
    ``(num_examples, num_users or num_items, num_factors)``.

    Args:
        num_users: The number of users of a database, at least 1.
        num_items: The number of items of a database, at least 1.
        num_factors: The number of latent factors, at least 1.
        feature_size: The number of features of a user and of an item,
            at least 1.
        noise_std: The standard deviation of the noise of the features
            and of the ratings, non-negative.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.relational import user_item_events
    >>> batch = user_item_events(num_users=5).sample(2, sizes={"event": 7}, rng=1)
    >>> batch["user_feature"].shape, batch["target"].shape
    (torch.Size([2, 5, 4]), torch.Size([2, 7]))

    ```
    """
    sizes = {
        "num_users": num_users,
        "num_items": num_items,
        "num_factors": num_factors,
        "feature_size": feature_size,
    }
    for name, value in sizes.items():
        validate_int(value, name=name)
        validate_ge(value, 1, name=name)
    validate_finite(noise_std, name="noise_std")
    validate_ge(noise_std, 0, name="noise_std")
    noise_std = float(noise_std)
    variables: dict[str, object] = {}
    outputs = []
    for table, key, size in (
        ("user", ct.USER, num_users),
        ("item", ct.ITEM, num_items),
    ):
        variables[f"{table}_loading"] = shared(
            Normal(std=num_factors**-0.5, shape=(num_factors, feature_size))
        )
        variables[f"{table}_factor"] = Normal(shape=(size, num_factors))
        variables[f"{table}_feature"] = add_noise(
            Ref(f"{table}_factor") @ Ref(f"{table}_loading"), noise_std, (size, feature_size)
        )
        variables[key] = Integer(0, size, axes="event")
        variables[f"{table}_row"] = TakeRows(axis="event")(key, f"{table}_factor")
        outputs.append(f"{table}_feature")
    score = Sum()(Ref("user_row") * Ref("item_row")) / math.sqrt(num_factors)
    variables[ct.TARGET] = add_noise(score, noise_std)
    outputs += [ct.USER, ct.ITEM, ct.TARGET, "user_factor", "item_factor"]
    return Model(
        variables,
        outputs=outputs,
        roles={
            "target": "target",
            "user_feature": "input",
            "item_feature": "input",
            "user": "input",
            "item": "input",
            "user_factor": "latent",
            "item_factor": "latent",
        },
    )
