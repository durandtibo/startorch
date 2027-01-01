r"""Contain the base class of the priors."""

from __future__ import annotations

__all__ = ["Prior"]

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from startorch.core.component import Component

if TYPE_CHECKING:
    from startorch.core.model import Model


class Prior(Component, ABC):
    r"""Define the base class of the distributions over models.

    A child class implements ``sample``, which only depends on the
    arguments of the prior and on the seed. The prior draws the structure
    of the model. The weights of a model are shared variables, drawn by
    ``Model.sample`` from its ``rng`` and ``tasks``.

    Example usage:

    ```pycon

    >>> from startorch.priors import TimeSeriesPrior
    >>> task = TimeSeriesPrior().sample(seed=12)
    >>> task.sample(4, sizes={"time": 64}, rng=0)["value"].shape
    torch.Size([4, 64])

    ```
    """

    @abstractmethod
    def sample(self, *, seed: int) -> Model:
        r"""Sample a model.

        Args:
            seed: The seed of the model.

        Returns:
            The model.

        Raises:
            TypeError: if ``seed`` is not an integer.
        """
