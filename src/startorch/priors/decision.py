r"""Contain the prior over decision processes."""

from __future__ import annotations

__all__ = ["DecisionProcessPrior"]

from typing import TYPE_CHECKING, Any

from typing_extensions import override

from startorch.core.stream import Stream
from startorch.datasets.decision import RandomMDP
from startorch.priors.base import Prior
from startorch.priors.utils import (
    draw_int,
    draw_uniform,
    validate_bounds,
    validate_int_bounds,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from startorch.core.model import Model


class DecisionProcessPrior(Prior):
    r"""Implement a prior over random Markov decision processes of
    different sizes, discounts and amounts of exploration.

    A task is a ``datasets.decision.RandomMDP``: all its examples have the
    same sizes, and each one has its own process.

    Args:
        num_states: The bounds of the number of states, at least 2.
        num_actions: The bounds of the number of actions, at least 2.
        discount: The bounds of the discount, in ``[0, 1]``.
        epsilon: The bounds of the probability of a uniform action, in
            ``[0, 1]``.

    Raises:
        TypeError: if an argument has an incorrect type.
        ValueError: if bounds are not valid.

    Example usage:

    ```pycon

    >>> from startorch.priors import DecisionProcessPrior
    >>> task = DecisionProcessPrior().sample(seed=1)
    >>> task.sample(4, sizes={"time": 10}, rng=1)["action"].shape
    torch.Size([4, 10])

    ```
    """

    def __init__(
        self,
        *,
        num_states: Sequence[int] = (2, 20),
        num_actions: Sequence[int] = (2, 5),
        discount: Sequence[float] = (0.5, 0.99),
        epsilon: Sequence[float] = (0.0, 1.0),
    ) -> None:
        super().__init__()
        self._num_states = validate_int_bounds(num_states, low=2, name="num_states")
        self._num_actions = validate_int_bounds(num_actions, low=2, name="num_actions")
        self._discount = validate_bounds(discount, low=0.0, name="discount")
        self._epsilon = validate_bounds(epsilon, low=0.0, name="epsilon")
        for name, bounds in (("discount", self._discount), ("epsilon", self._epsilon)):
            if bounds[1] > 1:
                msg = f"The bounds of `{name}` have to be at most 1 (received {bounds})"
                raise ValueError(msg)

    @override
    def _get_repr_args(self) -> dict[str, Any]:
        return {
            "num_states": self._num_states,
            "num_actions": self._num_actions,
            "discount": self._discount,
            "epsilon": self._epsilon,
        }

    @override
    def sample(self, *, seed: int) -> Model:
        generator = Stream(seed).child("prior").torch("cpu")
        return RandomMDP(
            num_states=draw_int(*self._num_states, generator),
            num_actions=draw_int(*self._num_actions, generator),
            discount=draw_uniform(*self._discount, generator),
            epsilon=draw_uniform(*self._epsilon, generator),
        )
