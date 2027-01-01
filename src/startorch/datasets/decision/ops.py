r"""Contain the operations that solve and run Markov decision
processes."""

from __future__ import annotations

__all__ = ["OptimalPolicy", "Rollout"]

from typing import ClassVar

import torch
from coola.validation import validate_finite, validate_int, validate_isinstance, validate_range
from typing_extensions import override

from startorch.core.op import Op
from startorch.core.var import Var


class OptimalPolicy(Op):
    r"""Implement the operation that finds the optimal action of each
    state of Markov decision processes by value iteration.

    The inputs are the probabilities of the transitions, of shape
    ``(num_examples, num_states, num_actions, num_states)``, and the
    expected rewards, of shape
    ``(num_examples, num_states, num_actions)``. The output is the
    actions, of shape ``(num_examples, num_states)``. Between actions of
    the same value, the first one is chosen.

    Args:
        discount: The discount of the future rewards, in ``[0, 1]``.
        num_iterations: The number of iterations, at least 1.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.decision.ops import OptimalPolicy
    >>> # the action 1 stays in the state, which rewards in the state 1
    >>> transition = torch.tensor([[[[0.0, 1.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]]]])
    >>> reward = torch.tensor([[[0.0, 0.0], [0.0, 1.0]]])
    >>> OptimalPolicy().apply(transition, reward)
    tensor([[0, 1]])

    ```
    """

    num_inputs: ClassVar[int | None] = 2

    def __init__(self, *, discount: float = 0.9, num_iterations: int = 100) -> None:
        super().__init__()
        validate_finite(discount, name="discount")
        validate_range(discount, 0.0, 1.0, name="discount")
        validate_int(num_iterations, name="num_iterations")
        validate_range(num_iterations, 1, 1_000_000, name="num_iterations")
        self._discount = float(discount)
        self._num_iterations = int(num_iterations)

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        transition, reward = inputs
        value = reward.new_zeros(reward.shape[:2])
        for _ in range(self._num_iterations):
            quality = reward + self._discount * torch.einsum(
                "bsan,bn->bsa", transition.to(reward.dtype), value
            )
            value = quality.amax(dim=2)
        # a tolerance, so the actions that are equal up to rounding give the first one
        return (quality >= value.unsqueeze(2) - 1e-5).long().argmax(dim=2)

    @override
    def infer(self, *variables: Var) -> Var:
        _, reward = variables
        return Var("int", reward.shape[:1], categories=reward.shape[1])


class Rollout(Op):
    r"""Implement the operation that runs an epsilon-greedy policy in
    Markov decision processes.

    The first input contains values uniform in ``[0, 1)`` of shape
    ``(num_examples, time, 3)``. The three other inputs do not have the
    time axis: the probabilities of the transitions, of shape
    ``(num_examples, num_states, num_actions, num_states)``, the action
    of the policy in each state, of shape
    ``(num_examples, num_states)``, and the first state, of shape
    ``(num_examples,)``. At each step, the action is uniform with the
    probability ``epsilon``, and the one of the policy otherwise. The
    output is the state and the action of each step, of shape
    ``(num_examples, time, 2)``.

    Args:
        epsilon: The probability of a uniform action, in ``[0, 1]``.

    Raises:
        TypeError: if ``epsilon`` is not a number.
        ValueError: if ``epsilon`` is not in ``[0, 1]``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.decision.ops import Rollout
    >>> # the action 0 goes to the state 0 and the action 1 to the state 1
    >>> transition = torch.eye(2).expand(1, 2, 2, 2)
    >>> Rollout(epsilon=0.0).apply(
    ...     torch.zeros(1, 3, 3), transition, torch.tensor([[1, 0]]), torch.tensor([0])
    ... )
    tensor([[[0, 1],
             [1, 0],
             [0, 1]]])

    ```
    """

    num_inputs: ClassVar[int | None] = 4
    static_inputs: ClassVar[tuple[int, ...]] = (1, 2, 3)

    def __init__(self, *, epsilon: float) -> None:
        super().__init__()
        validate_isinstance(epsilon, (int, float), name="epsilon")
        validate_range(epsilon, 0.0, 1.0, name="epsilon")
        self._epsilon = float(epsilon)

    @property
    @override
    def axis(self) -> str:
        return "time"

    @override
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        uniform, transition, policy, state = inputs
        num_examples, length = uniform.shape[:2]
        num_states, num_actions = transition.shape[1:3]
        cumulative = transition.cumsum(dim=3).to(uniform.dtype)
        examples = torch.arange(num_examples, device=uniform.device)
        output = state.new_zeros(num_examples, length, 2)
        for step in range(length):
            explore, choice, move = uniform[:, step].unbind(dim=1)
            random = (choice * num_actions).long().clamp(max=num_actions - 1)
            action = torch.where(explore < self._epsilon, random, policy[examples, state])
            output[:, step, 0], output[:, step, 1] = state, action
            # the clamp: the probabilities can sum to slightly less than 1
            below = cumulative[examples, state, action] <= move.unsqueeze(1)
            state = below.sum(dim=1).clamp(max=num_states - 1)
        return output

    @override
    def infer(self, *variables: Var) -> Var:
        uniform = variables[0]
        return Var("int", (*uniform.shape[:-1], 2))
