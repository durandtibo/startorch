r"""Contain the tables of users, items and events."""

from __future__ import annotations

__all__ = ["UserItemEvents"]

import math
from typing import TYPE_CHECKING

import torch
from coola.random import make_torch_generator
from coola.validation import validate_finite, validate_ge, validate_int
from typing_extensions import override

from startorch import constants as ct
from startorch.core import Constant, Ref
from startorch.datasets.base import DatasetModel, add_noise
from startorch.laws import Integer, Normal
from startorch.ops import Sum, TakeRows

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class UserItemEvents(DatasetModel):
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
        seed: The seed of the functions that make the features, which
            all the databases share.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.relational import UserItemEvents
    >>> batch = UserItemEvents(num_users=5, seed=1).sample(2, sizes={"event": 7}, rng=1)
    >>> batch["user_feature"].shape, batch["target"].shape
    (torch.Size([2, 5, 4]), torch.Size([2, 7]))

    ```
    """

    def __init__(
        self,
        *,
        num_users: int = 20,
        num_items: int = 10,
        num_factors: int = 2,
        feature_size: int = 4,
        noise_std: float = 0.1,
        seed: int,
    ) -> None:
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
        validate_int(seed, name="seed")
        super().__init__(
            **{name: int(value) for name, value in sizes.items()},
            noise_std=float(noise_std),
            seed=int(seed),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_factors, feature_size = self._args["num_factors"], self._args["feature_size"]
        noise_std = self._args["noise_std"]
        generator = make_torch_generator(self._args["seed"])
        variables: dict[str, object] = {}
        outputs = []
        for table, key, size in (
            ("user", ct.USER, self._args["num_users"]),
            ("item", ct.ITEM, self._args["num_items"]),
        ):
            loading = torch.randn(
                num_factors, feature_size, generator=generator, device="cpu"
            ) / math.sqrt(num_factors)
            variables[f"{table}_factor"] = Normal(shape=(size, num_factors))
            variables[f"{table}_feature"] = add_noise(
                Ref(f"{table}_factor") @ Constant(loading), noise_std, (size, feature_size)
            )
            variables[key] = Integer(0, size, axes="event")
            variables[f"{table}_row"] = TakeRows(axis="event")(key, f"{table}_factor")
            outputs.append(f"{table}_feature")
        score = Sum()(Ref("user_row") * Ref("item_row")) / math.sqrt(num_factors)
        variables[ct.TARGET] = add_noise(score, noise_std)
        outputs += [ct.USER, ct.ITEM, ct.TARGET, "user_factor", "item_factor"]
        return variables, outputs
