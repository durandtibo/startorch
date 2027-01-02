r"""Contain the bandits, the random Markov decision processes and the
grid worlds."""

from __future__ import annotations

__all__ = ["Bandit", "GridWorld", "RandomMDP"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_ge, validate_int, validate_number, validate_range
from typing_extensions import override

from startorch import constants as ct
from startorch.core import Constant, Ref
from startorch.datasets.base import DatasetModel, add_noise
from startorch.datasets.decision.ops import OptimalPolicy, Rollout
from startorch.laws import Dirichlet, Integer, Normal, Uniform
from startorch.ops import Argmax, Cast, Lut, Sum, TakeRows
from startorch.utils.validation import validate_noise_std

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from startorch.core import Expr


def _check_size(value: int, name: str, minimum: int = 1) -> int:
    r"""Check a size.

    Args:
        value: The size.
        name: The name of the argument.
        minimum: The smallest valid value.

    Returns:
        The size, as an ``int``.

    Raises:
        TypeError: if it is not an integer.
        ValueError: if it is lower than ``minimum``.
    """
    validate_int(value, name=name)
    validate_ge(value, minimum, name=name)
    return int(value)


def _check_probability(value: float, name: str) -> float:
    r"""Check a probability.

    Args:
        value: The probability.
        name: The name of the argument.

    Returns:
        The probability, as a ``float``.

    Raises:
        TypeError: if it is not a number.
        ValueError: if it is not in ``[0, 1]``.
    """
    validate_number(value, name=name)
    validate_range(value, 0.0, 1.0, name=name)
    return float(value)


def _run_policy(
    epsilon: float, transition: str, policy: str, start: str, num_actions: int
) -> dict[str, Expr]:
    r"""Make the variables of a trajectory of an epsilon-greedy policy.

    Args:
        epsilon: The probability of a uniform action.
        transition: The name of the variable of the transitions.
        policy: The name of the variable of the optimal actions.
        start: The name of the variable of the first state.
        num_actions: The number of actions.

    Returns:
        The state, the action and the optimal action of each step.
    """
    return {
        "noise": Uniform(shape=(3,), axes="time"),
        "trajectory": Rollout(epsilon=epsilon)("noise", transition, policy, start),
        ct.STATE: Ref("trajectory")[0],
        "action": Cast("long", num_categories=num_actions)(Ref("trajectory")[1]),
        "optimal_action": TakeRows()(ct.STATE, policy),
    }


class Bandit(DatasetModel):
    r"""Implement the trajectories of multi-armed bandits.

    Each example has its own bandit: the mean reward of each arm is drawn
    from a standard Normal law. At each step a uniform arm is pulled and
    gives its mean plus a Gaussian noise.

    The batch has the keys ``'action'`` and ``'reward'``, of shape
    ``(num_examples, time)``, ``'optimal_action'``, the arm with the
    largest mean, of shape ``(num_examples, 1)``, and ``'mean'``, of
    shape ``(num_examples, num_arms)``.

    Args:
        num_arms: The number of arms, at least 2.
        noise_std: The standard deviation of the noise of the rewards.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.decision import Bandit
    >>> batch = Bandit(num_arms=4).sample(2, sizes={"time": 6}, rng=1)
    >>> batch["reward"].shape, batch["optimal_action"].shape
    (torch.Size([2, 6]), torch.Size([2, 1]))

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {
        ct.STATE: "input",
        "action": "input",
        "reward": "input",
        "optimal_action": "target",
        "mean": "latent",
        "goal": "latent",
        "transition": "latent",
        "expected_reward": "latent",
    }

    def __init__(self, *, num_arms: int = 5, noise_std: float = 0.1) -> None:
        super().__init__(
            num_arms=_check_size(num_arms, "num_arms", 2),
            noise_std=validate_noise_std(noise_std),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_arms = self._args["num_arms"]
        variables = {
            "mean": Normal(shape=(num_arms,)),
            "action": Integer(0, num_arms, axes="time"),
            "reward": add_noise(TakeRows()("action", "mean"), self._args["noise_std"]),
            "optimal_action": Argmax()("mean"),
        }
        return variables, ["action", "reward", "optimal_action", "mean"]


class RandomMDP(DatasetModel):
    r"""Implement the trajectories of random Markov decision processes.

    Each example has its own process: the probabilities of the next state
    of each pair (state, action) are drawn from a uniform Dirichlet law,
    and its expected reward uniformly in ``[0, 1)``. The first state is
    uniform. At each step the action is the optimal one, found by value
    iteration, or, with the probability ``epsilon``, a uniform one.

    The batch has the keys ``'state'``, ``'action'``, ``'reward'`` and
    ``'optimal_action'``, of shape ``(num_examples, time)``, then the
    truth, ``'transition'``, of shape
    ``(num_examples, num_states, num_actions, num_states)``, and
    ``'expected_reward'``, of shape
    ``(num_examples, num_states, num_actions)``.

    Args:
        num_states: The number of states, at least 2.
        num_actions: The number of actions, at least 2.
        discount: The discount of the future rewards, in ``[0, 1]``.
        epsilon: The probability of a uniform action, in ``[0, 1]``.
        noise_std: The standard deviation of the noise of the rewards.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.decision import RandomMDP
    >>> batch = RandomMDP(num_states=4, num_actions=3).sample(2, sizes={"time": 6}, rng=1)
    >>> batch["state"].shape, batch["transition"].shape
    (torch.Size([2, 6]), torch.Size([2, 4, 3, 4]))

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {
        ct.STATE: "input",
        "action": "input",
        "reward": "input",
        "optimal_action": "target",
        "mean": "latent",
        "goal": "latent",
        "transition": "latent",
        "expected_reward": "latent",
    }

    def __init__(
        self,
        *,
        num_states: int = 10,
        num_actions: int = 4,
        discount: float = 0.9,
        epsilon: float = 1.0,
        noise_std: float = 0.0,
    ) -> None:
        super().__init__(
            num_states=_check_size(num_states, "num_states", 2),
            num_actions=_check_size(num_actions, "num_actions", 2),
            discount=_check_probability(discount, "discount"),
            epsilon=_check_probability(epsilon, "epsilon"),
            noise_std=validate_noise_std(noise_std),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        num_states, num_actions = self._args["num_states"], self._args["num_actions"]
        variables = {
            "transition": Dirichlet(
                torch.ones(num_states, device="cpu"), shape=(num_states, num_actions)
            ),
            "expected_reward": Uniform(shape=(num_states, num_actions)),
            "policy": OptimalPolicy(discount=self._args["discount"])(
                "transition", "expected_reward"
            ),
            "start": Integer(0, num_states),
            **_run_policy(self._args["epsilon"], "transition", "policy", "start", num_actions),
        }
        # the expected reward of the action of each step, among the ones of its state
        rewards = TakeRows()(ct.STATE, "expected_reward") * Lut(
            torch.eye(num_actions, device="cpu")
        )("action")
        variables["reward"] = add_noise(Sum()(rewards), self._args["noise_std"])
        outputs = [ct.STATE, "action", "reward", "optimal_action", "transition", "expected_reward"]
        return variables, outputs


class GridWorld(DatasetModel):
    r"""Implement the trajectories of grid worlds with a hidden goal.

    Each example has its own goal, a uniform cell of a
    ``size`` x ``size`` grid. The state is the cell ``row * size +
    column`` of the agent, and the actions are stay (0), up (1), down (2),
    left (3) and right (4). A move out of the grid leaves the agent where
    it is. The reward is 1 at the steps where the agent is on the goal.
    The first cell is uniform. At each step the action is the optimal one,
    which moves to the row of the goal then to its column, or, with the
    probability ``epsilon``, a uniform one.

    The batch has the keys ``'state'``, ``'action'``, ``'reward'`` and
    ``'optimal_action'``, of shape ``(num_examples, time)``, and
    ``'goal'``, of shape ``(num_examples,)``.

    Args:
        size: The number of rows and of columns, at least 2.
        epsilon: The probability of a uniform action, in ``[0, 1]``.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.decision import GridWorld
    >>> batch = GridWorld(size=3).sample(2, sizes={"time": 6}, rng=1)
    >>> batch["state"].shape, batch["goal"].shape
    (torch.Size([2, 6]), torch.Size([2]))

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {
        ct.STATE: "input",
        "action": "input",
        "reward": "input",
        "optimal_action": "target",
        "mean": "latent",
        "goal": "latent",
        "transition": "latent",
        "expected_reward": "latent",
    }

    def __init__(self, *, size: int = 5, epsilon: float = 1.0) -> None:
        super().__init__(
            size=_check_size(size, "size", 2), epsilon=_check_probability(epsilon, "epsilon")
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        transition, policy = self._make_tables()
        num_states = len(transition)
        variables = {
            "goal": Integer(0, num_states),
            "transition": Constant(transition),
            "policy": Lut(policy)("goal"),
            "start": Integer(0, num_states),
            **_run_policy(self._args["epsilon"], "transition", "policy", "start", 5),
        }
        on_goal = (Ref("goal") <= Ref(ct.STATE)) * (Ref(ct.STATE) <= Ref("goal"))
        variables["reward"] = Cast(torch.get_default_dtype())(on_goal)
        return variables, [ct.STATE, "action", "reward", "optimal_action", "goal"]

    def _make_tables(self) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Make the transitions of the grid and the optimal actions of
        all the goals.

        Returns:
            The probabilities of the transitions, of shape
                ``(num_states, 5, num_states)``, and the optimal action,
                of shape ``(goal, state)``, with
                ``num_states = size ** 2``.
        """
        size = self._args["size"]
        cells = torch.arange(size * size, device="cpu")
        rows, columns = cells // size, cells % size
        next_rows = torch.stack(
            [rows, (rows - 1).clamp(min=0), (rows + 1).clamp(max=size - 1), rows, rows], dim=1
        )
        next_columns = torch.stack(
            [
                columns,
                columns,
                columns,
                (columns - 1).clamp(min=0),
                (columns + 1).clamp(max=size - 1),
            ],
            dim=1,
        )
        transition = torch.nn.functional.one_hot(next_rows * size + next_columns, size * size)
        goal_rows, goal_columns = rows.unsqueeze(1), columns.unsqueeze(1)
        policy = torch.where(
            goal_rows < rows,
            1,
            torch.where(
                goal_rows > rows,
                2,
                torch.where(goal_columns < columns, 3, torch.where(goal_columns > columns, 4, 0)),
            ),
        )
        return transition.to(torch.get_default_dtype()), policy
