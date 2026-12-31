r"""Contain the example generator of ratings of items by users."""

from __future__ import annotations

from typing import TYPE_CHECKING

__all__ = ["Interactions"]

import math

import torch
from coola.random import make_torch_generator
from coola.validation import validate_finite, validate_ge, validate_int

from startorch import constants as ct
from startorch.core.field import Field
from startorch.example.tabular.base import FlatExampleGenerator

if TYPE_CHECKING:
    from startorch.core.stream import Stream


class Interactions(FlatExampleGenerator):
    r"""Implement an example generator of ratings of items by users, from
    latent factors.

    An example is a uniform ``user`` and a uniform ``item``, and its
    ``target`` is the rating
    ``user_factors[user] @ item_factors[item] + noise_std * e`` with a
    standard Normal ``e``. The factors are Normal values drawn from
    ``seed`` at construction, scaled so that the variance of the rating
    without noise is 1. A pair can be drawn several times.

    Args:
        num_users: The number of users, at least 1.
        num_items: The number of items, at least 1.
        num_factors: The number of latent factors, at least 1.
        noise_std: The standard deviation of the noise of the ratings,
            finite and non-negative.
        seed: The seed of the factors.

    Raises:
        TypeError: if a parameter has not the right type.
        ValueError: if a parameter is not in its range.

    Example usage:

    ```pycon

    >>> from startorch.example.tabular import Interactions
    >>> Interactions(num_users=100, num_items=50, seed=1).generate((4,))
    {'user': tensor([...]), 'item': tensor([...]), 'target': tensor([...])}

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
        super().__init__()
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
        self._num_users = int(num_users)
        self._num_items = int(num_items)
        self._num_factors = int(num_factors)
        self._noise_std = float(noise_std)
        self._seed = int(seed)
        generator = make_torch_generator(self._seed)
        self._user_factors = torch.randn(
            self._num_users, self._num_factors, generator=generator, device="cpu"
        ) / math.sqrt(self._num_factors)
        self._item_factors = torch.randn(
            self._num_items, self._num_factors, generator=generator, device="cpu"
        )
        self.spec = {
            ct.USER: Field("int", (), time=False),
            ct.ITEM: Field("int", (), time=False),
            ct.TARGET: Field("float", (), time=False),
        }

    def _generate_flat(
        self, num_examples: int, *, stream: Stream, device: torch.device
    ) -> dict[str, torch.Tensor]:
        user = torch.randint(
            self._num_users,
            (num_examples,),
            generator=stream.child("user").torch(device),
            device=device,
        )
        item = torch.randint(
            self._num_items,
            (num_examples,),
            generator=stream.child("item").torch(device),
            device=device,
        )
        noise = torch.randn(
            num_examples, generator=stream.child("noise").torch(device), device=device
        )
        rating = (self._user_factors.to(device)[user] * self._item_factors.to(device)[item]).sum(
            dim=1
        )
        return {ct.USER: user, ct.ITEM: item, ct.TARGET: rating + self._noise_std * noise}
