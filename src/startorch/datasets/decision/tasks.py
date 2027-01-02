r"""Contain the contextual bandits, the partially observed Markov
decision processes and the repeated matrix games."""

from __future__ import annotations

__all__ = [
    "arm_means",
    "belief_states",
    "contextual_bandit",
    "matrix_game",
    "partially_observed_mdp",
    "pomdp_trajectory",
    "qmdp_actions",
    "zero_sum_strategies",
]

import itertools

import torch
from coola.validation import (
    validate_ge,
    validate_int,
    validate_le,
    validate_number,
    validate_range,
)

from startorch import constants as ct
from startorch.core.expr import Ref
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.core.op import op
from startorch.core.var import Var
from startorch.datasets.base import add_noise
from startorch.laws import Dirichlet, Integer, Normal, Uniform
from startorch.ops import Argmax, Lut, Sum
from startorch.utils.validation import validate_noise_std

# the largest number of actions whose supports are enumerated
_MAX_ACTIONS = 6
# the number of games solved at once
_CHUNK_SIZE = 256


def _check_size(value: int, name: str, minimum: int = 2) -> int:
    r"""Check a size.

    Args:
        value: The size.
        name: The name of the argument.
        minimum: The smallest valid size.

    Returns:
        The size.
    """
    validate_int(value, name=name)
    validate_ge(value, minimum, name=name)
    return int(value)


def _infer_arm_means(*variables: Var, **_: object) -> Var:
    r"""Describe the output of ``arm_means``.

    Returns:
        The description of the means of a step.
    """
    return Var("float", variables[1].shape[:1])


@op(infer=_infer_arm_means, axis="time")
def arm_means(feature: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    r"""Compute the mean reward of each arm at each step.

    Args:
        feature: The contexts, of shape
            ``(num_examples, length, num_features)``.
        weights: The weights of the arms, of shape
            ``(num_examples, length, num_arms, num_features)``.

    Returns:
        The means, of shape ``(num_examples, length, num_arms)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.decision.tasks import arm_means
    >>> arm_means.apply(torch.tensor([[[2.0]]]), torch.tensor([[[[1.0], [-1.0]]]]))
    tensor([[[ 2., -2.]]])

    ```
    """
    return (weights @ feature.unsqueeze(-1)).squeeze(-1)


def _sample_index(probabilities: torch.Tensor, uniform: torch.Tensor) -> torch.Tensor:
    r"""Draw indices from categorical laws with uniform values.

    Args:
        probabilities: The probabilities, along the last dimension.
        uniform: Values in ``[0, 1)``, of the shape of ``probabilities``
            without its last dimension.

    Returns:
        The indices, of the shape of ``uniform``.
    """
    below = probabilities.cumsum(dim=-1) < uniform.unsqueeze(-1)
    return below.sum(dim=-1).clamp_max(probabilities.shape[-1] - 1)


def _infer_trajectory(*_: Var, **__: object) -> Var:
    r"""Describe the output of ``pomdp_trajectory``.

    Returns:
        The description of the state and the observation of a step.
    """
    return Var("int", (2,))


@op(infer=_infer_trajectory, axis="time")
def pomdp_trajectory(
    noise: torch.Tensor, action: torch.Tensor, transition: torch.Tensor, emission: torch.Tensor
) -> torch.Tensor:
    r"""Draw the states and the observations of partially observed Markov
    decision processes, from a uniform first state.

    Args:
        noise: Uniform values, of shape ``(num_examples, length, 2)``.
        action: The actions, of shape ``(num_examples, length)``.
        transition: The probabilities of the next state, of shape
            ``(num_examples, length, num_states, num_actions,
            num_states)``, the same at all the steps.
        emission: The probabilities of the observations, of shape
            ``(num_examples, length, num_states, num_observations)``.

    Returns:
        The state and the observation of each step, of shape
            ``(num_examples, length, 2)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.decision.tasks import pomdp_trajectory
    >>> swap = torch.tensor([[[0.0, 1.0]], [[1.0, 0.0]]]).expand(1, 3, 2, 1, 2)
    >>> emission = torch.eye(2).expand(1, 3, 2, 2)
    >>> noise = torch.full((1, 3, 2), 0.25)
    >>> pomdp_trajectory.apply(noise, torch.zeros(1, 3).long(), swap, emission)
    tensor([[[0, 0],
             [1, 1],
             [0, 0]]])

    ```
    """
    batch, length = action.shape
    result = action.new_zeros(batch, length, 2)
    if length == 0:
        return result
    examples = torch.arange(batch, device=action.device)
    num_states = emission.shape[-2]
    prior = noise.new_full((batch, num_states), 1.0 / num_states)
    for t in range(length):
        state = _sample_index(prior, noise[:, t, 0])
        result[:, t, 0] = state
        result[:, t, 1] = _sample_index(emission[examples, t, state], noise[:, t, 1])
        prior = transition[examples, t, state, action[:, t]]
    return result


def _infer_beliefs(*variables: Var, **_: object) -> Var:
    r"""Describe the output of ``belief_states``.

    Returns:
        The description of the belief of a step.
    """
    return Var("float", variables[3].shape[:1])


@op(infer=_infer_beliefs, axis="time")
def belief_states(
    trajectory: torch.Tensor,
    action: torch.Tensor,
    transition: torch.Tensor,
    emission: torch.Tensor,
) -> torch.Tensor:
    r"""Compute the exact probabilities of the state at each step, from
    the observations up to this step and the previous actions.

    Args:
        trajectory: The states, which are not read, and the observations,
            see ``pomdp_trajectory``.
        action: The actions, see ``pomdp_trajectory``.
        transition: The probabilities of the next state.
        emission: The probabilities of the observations.

    Returns:
        The probabilities, of shape
            ``(num_examples, length, num_states)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.decision.tasks import belief_states
    >>> stay = torch.eye(2).reshape(2, 1, 2).expand(1, 1, 2, 1, 2)
    >>> emission = torch.tensor([[0.75, 0.25], [0.25, 0.75]]).expand(1, 1, 2, 2)
    >>> belief_states.apply(
    ...     torch.tensor([[[0, 0]]]), torch.zeros(1, 1).long(), stay, emission
    ... )
    tensor([[[0.7500, 0.2500]]])

    ```
    """
    batch, length = action.shape
    num_states = emission.shape[-2]
    beliefs = emission.new_zeros(batch, length, num_states)
    if length == 0:
        return beliefs
    examples = torch.arange(batch, device=action.device)
    prior = emission.new_full((batch, num_states), 1.0 / num_states)
    for t in range(length):
        posterior = prior * emission[examples, t, :, trajectory[:, t, 1]]
        posterior = posterior / posterior.sum(dim=-1, keepdim=True)
        beliefs[:, t] = posterior
        taken = transition[examples, t, :, action[:, t]]
        prior = (posterior.unsqueeze(1) @ taken).squeeze(1)
    return beliefs


def _infer_actions(*variables: Var, **_: object) -> Var:
    r"""Describe the output of ``qmdp_actions``.

    Returns:
        The description of the action of a step.
    """
    return Var("int", (), categories=variables[2].shape[-1])


@op(infer=_infer_actions, axis="time")
def qmdp_actions(
    belief: torch.Tensor,
    transition: torch.Tensor,
    reward: torch.Tensor,
    *,
    discount: float,
    num_iterations: int = 100,
) -> torch.Tensor:
    r"""Choose the actions of the QMDP policy: the ones of the highest
    value, under the belief, of the fully observed process.

    It is an approximation of the optimal policy, which does not value
    the actions that only give information.

    Args:
        belief: The probabilities of the state, of shape
            ``(num_examples, length, num_states)``.
        transition: The probabilities of the next state, see
            ``pomdp_trajectory``.
        reward: The expected rewards, of shape
            ``(num_examples, length, num_states, num_actions)``.
        discount: The discount of the future rewards.
        num_iterations: The number of value iterations.

    Returns:
        The actions, of shape ``(num_examples, length)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.decision.tasks import qmdp_actions
    >>> stay = torch.eye(2).reshape(2, 1, 2).repeat(1, 2, 1).expand(1, 1, 2, 2, 2)
    >>> reward = torch.eye(2).expand(1, 1, 2, 2)
    >>> qmdp_actions.apply(torch.tensor([[[0.2, 0.8]]]), stay, reward, discount=0.5)
    tensor([[1]])

    ```
    """
    if belief.shape[1] == 0:
        return belief.new_zeros(belief.shape[:2]).long()
    transition, reward = transition[:, 0], reward[:, 0]
    quality = reward
    for _ in range(num_iterations):
        quality = reward + discount * torch.einsum("bsan,bn->bsa", transition, quality.amax(dim=-1))
    return (belief @ quality).argmax(dim=-1)


def _infer_strategies(*variables: Var, **_: object) -> Var:
    r"""Describe the output of ``zero_sum_strategies``.

    Returns:
        The description of the two strategies.
    """
    return Var("float", (2, variables[0].shape[-1]))


@op(infer=_infer_strategies)
def zero_sum_strategies(payoff: torch.Tensor) -> torch.Tensor:
    r"""Compute the equilibrium of zero-sum matrix games by support
    enumeration.

    Each game has an equilibrium of two strategies whose supports have the
    same size, so the linear system of every pair of supports is solved
    and the pair of the lowest exploitability is kept. The equilibrium is
    then exact up to rounding. The cost grows as the number of pairs of
    supports, so the games have at most 6 actions.

    Args:
        payoff: The payoffs of the row player, of shape
            ``(num_examples, num_actions, num_actions)``. The column
            player receives their opposite.

    Returns:
        The strategies of the row then of the column player, of shape
            ``(num_examples, 2, num_actions)``. They are ``nan`` for a
            game whose payoffs are not finite.

    Raises:
        ValueError: if the games are not square or have more than 6
            actions.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.decision.tasks import zero_sum_strategies
    >>> zero_sum_strategies.apply(torch.tensor([[[1.0, -1.0], [-1.0, 1.0]]]))
    tensor([[[0.5000, 0.5000],
             [0.5000, 0.5000]]])

    ```
    """
    num_actions = payoff.shape[-1]
    if payoff.shape[-2] != num_actions or num_actions > _MAX_ACTIONS:
        msg = (
            f"The games have to be square with at most {_MAX_ACTIONS} actions "
            f"(received the shape {tuple(payoff.shape)})"
        )
        raise ValueError(msg)
    # in chunks, which bounds the memory of the linear systems
    chunks = [_solve_games(chunk) for chunk in payoff.double().split(_CHUNK_SIZE)]
    return torch.cat(chunks).to(payoff.dtype)


def _solve_games(payoff: torch.Tensor) -> torch.Tensor:
    r"""Find the equilibrium of zero-sum matrix games among all the pairs
    of supports of the same size.

    Args:
        payoff: The payoffs of the row player, of shape
            ``(num_games, num_actions, num_actions)``.

    Returns:
        The strategies, of shape ``(num_games, 2, num_actions)``.
    """
    num_actions = payoff.shape[-1]
    candidates = [_solve_supports(payoff, size) for size in range(1, num_actions + 1)]
    strategies = torch.cat([strategy for strategy, _ in candidates], dim=1)
    gaps = torch.cat([gap for _, gap in candidates], dim=1)
    # the first pair, of the smallest supports, among the ones that are as good
    best = (gaps <= gaps.amin(dim=1, keepdim=True) + 1e-9).int().argmax(dim=1)
    games = torch.arange(len(payoff), device=payoff.device)
    output = strategies[games, best]
    return output.masked_fill(gaps[games, best].isinf()[:, None, None], torch.nan)


def _solve_supports(payoff: torch.Tensor, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Solve the games for all the pairs of supports of one size.

    On its support, each strategy makes the other player indifferent
    between the actions of its own support.

    Args:
        payoff: The payoffs of the row player, of shape
            ``(num_games, num_actions, num_actions)``.
        size: The number of actions of each support.

    Returns:
        The strategies of each pair, of shape
            ``(num_games, num_pairs, 2, num_actions)``, and their
            exploitability, of shape ``(num_games, num_pairs)``, infinite
            if a pair gives no strategies.
    """
    num_games, num_actions = payoff.shape[:2]
    supports = torch.tensor(
        list(itertools.combinations(range(num_actions), size)), device=payoff.device
    )
    rows = supports.repeat_interleave(len(supports), dim=0)
    columns = supports.repeat(len(supports), 1)
    num_pairs = len(rows)
    matrix = payoff[:, rows[:, :, None], columns[:, None, :]]
    rhs = payoff.new_zeros(num_games, num_pairs, size + 1, 1)
    rhs[..., size, 0] = 1.0
    strategies, valid = [], None
    # the row player makes the column one indifferent, so its system is transposed
    for block, support in ((matrix.mT, rows), (matrix, columns)):
        system = payoff.new_zeros(num_games, num_pairs, size + 1, size + 1)
        system[..., :size, :size] = block
        system[..., :size, size] = -1.0
        system[..., size, :size] = 1.0
        solution, info = torch.linalg.solve_ex(system, rhs)
        weights = solution[..., :size, 0]
        # a singular system gives no weights, and a negative weight no strategy
        ok = (info == 0) & (weights >= -1e-9).all(dim=-1)
        valid = ok if valid is None else valid & ok
        full = payoff.new_zeros(num_games, num_pairs, num_actions).scatter_(
            -1, support.expand(num_games, num_pairs, size), weights.clamp(min=0.0)
        )
        strategies.append(full / full.sum(dim=-1, keepdim=True))
    row, column = strategies
    gains = (payoff.unsqueeze(1) @ column.unsqueeze(-1)).squeeze(-1)
    losses = (row.unsqueeze(-2) @ payoff.unsqueeze(1)).squeeze(-2)
    gap = gains.amax(dim=-1) - losses.amin(dim=-1)
    gap = gap.masked_fill(~valid | gap.isnan(), torch.inf)
    return torch.stack(strategies, dim=2), gap


def _infer_payoff_values(*_: Var, **__: object) -> Var:
    r"""Describe the output of ``_payoff_values``.

    Returns:
        The description of a floating scalar.
    """
    return Var("float", ())


@op(infer=_infer_payoff_values, axis="time")
def _payoff_values(
    action: torch.Tensor, opponent: torch.Tensor, payoff: torch.Tensor
) -> torch.Tensor:
    r"""Read the payoff of the two actions of each step.

    Args:
        action: The actions of the row player, of shape
            ``(num_examples, length)``.
        opponent: The actions of the column player, of the shape of
            ``action``.
        payoff: The payoffs, of shape
            ``(num_examples, length, num_actions, num_actions)``.

    Returns:
        The payoffs, of the shape of ``action``.
    """
    num_actions = payoff.shape[-1]
    index = action * num_actions + opponent
    return payoff.flatten(-2).gather(-1, index.unsqueeze(-1)).squeeze(-1)


@op(infer=_infer_payoff_values, axis="time")
def _state_rewards(state: torch.Tensor, action: torch.Tensor, reward: torch.Tensor) -> torch.Tensor:
    r"""Read the expected reward of the state and the action of each
    step.

    Args:
        state: The one-hot states, of shape
            ``(num_examples, length, num_states)``.
        action: The actions, of shape ``(num_examples, length)``.
        reward: The expected rewards, of shape
            ``(num_examples, length, num_states, num_actions)``.

    Returns:
        The rewards, of shape ``(num_examples, length)``.
    """
    per_action = (state.to(reward.dtype).unsqueeze(-2) @ reward).squeeze(-2)
    return per_action.gather(-1, action.unsqueeze(-1)).squeeze(-1)


@recipe(
    difficulty=("num_arms", "feature_size", "noise_std"), budget_ms=10.0, defaults={"time": 100}
)
def contextual_bandit(*, num_arms: int = 5, feature_size: int = 5, noise_std: float = 0.1) -> Model:
    r"""Implement the trajectories of linear contextual bandits.

    Each example has its own bandit: the weights of each arm are standard
    Normal. At each step a standard Normal context is seen, a uniform arm
    is pulled and gives ``context @ weights`` plus a Gaussian noise.

    The batch has the keys ``'feature'``, of shape
    ``(num_examples, time, feature_size)``, ``'action'``, ``'reward'``
    and ``'optimal_action'``, of shape ``(num_examples, time)``, and
    ``'weights'``, of shape
    ``(num_examples, num_arms, feature_size)``.

    Args:
        num_arms: The number of arms, at least 2.
        feature_size: The size of the context, at least 1.
        noise_std: The standard deviation of the noise of the rewards.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.decision import contextual_bandit
    >>> batch = contextual_bandit(num_arms=3).sample(2, sizes={"time": 6}, rng=1)
    >>> batch["feature"].shape, batch["optimal_action"].shape
    (torch.Size([2, 6, 5]), torch.Size([2, 6]))

    ```
    """
    num_arms = _check_size(num_arms, "num_arms")
    feature_size = _check_size(feature_size, "feature_size", 1)
    noise_std = validate_noise_std(noise_std)
    variables = {
        "weights": Normal(shape=(num_arms, feature_size)),
        ct.FEATURE: Normal(shape=(feature_size,), axes="time"),
        "means": arm_means(ct.FEATURE, "weights"),
        "action": Integer(0, num_arms, axes="time"),
        # the arm of the highest mean, without its last dimension
        "optimal_action": Sum()(Argmax()("means")),
    }
    taken = Ref("means") * Lut(torch.eye(num_arms, device="cpu"))("action")
    variables["reward"] = add_noise(Sum()(taken), noise_std)
    return Model(
        variables,
        outputs=[ct.FEATURE, "action", "reward", "optimal_action", "weights"],
        roles={
            "feature": "input",
            "action": "input",
            "reward": "input",
            "optimal_action": "target",
            "weights": "latent",
        },
    )


@recipe(
    difficulty=("num_states", "num_observations", "noise_std"),
    budget_ms=50.0,
    defaults={"time": 100},
)
def partially_observed_mdp(
    *,
    num_states: int = 4,
    num_actions: int = 3,
    num_observations: int = 4,
    discount: float = 0.9,
    noise_std: float = 0.0,
) -> Model:
    r"""Implement the trajectories of random partially observed Markov
    decision processes, with the exact belief and a reference policy.

    Each example has its own process: the probabilities of the next state
    and of the observations are drawn from Dirichlet laws, and the
    expected rewards uniformly in ``[0, 1)``. The actions are uniform.

    The batch has the keys ``'observation'``, ``'action'``, ``'reward'``,
    ``'state'`` and ``'policy_action'``, of shape
    ``(num_examples, time)``, and ``'belief'``, of shape
    ``(num_examples, time, num_states)``, the probabilities of the state
    given the observations and the previous actions.
    ``'policy_action'`` is the action of the QMDP policy, which is not
    always optimal, see ``qmdp_actions``.

    Args:
        num_states: The number of states, at least 2.
        num_actions: The number of actions, at least 2.
        num_observations: The number of observations, at least 2.
        discount: The discount of the future rewards, in ``[0, 1]``.
        noise_std: The standard deviation of the noise of the rewards.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.decision import partially_observed_mdp
    >>> batch = partially_observed_mdp().sample(2, sizes={"time": 6}, rng=1)
    >>> batch["observation"].shape, batch["belief"].shape
    (torch.Size([2, 6]), torch.Size([2, 6, 4]))

    ```
    """
    num_states = _check_size(num_states, "num_states")
    num_actions = _check_size(num_actions, "num_actions")
    num_observations = _check_size(num_observations, "num_observations")
    validate_number(discount, name="discount")
    validate_range(discount, 0.0, 1.0, name="discount")
    noise_std = validate_noise_std(noise_std)
    variables = {
        "transition": Dirichlet(
            torch.ones(num_states, device="cpu"), shape=(num_states, num_actions)
        ),
        "emission": Dirichlet(
            torch.full((num_observations,), 0.3, device="cpu"), shape=(num_states,)
        ),
        "expected_reward": Uniform(shape=(num_states, num_actions)),
        "action": Integer(0, num_actions, axes="time"),
        "noise": Uniform(shape=(2,), axes="time"),
        "trajectory": pomdp_trajectory("noise", "action", "transition", "emission"),
        ct.STATE: Ref("trajectory")[0],
        "observation": Ref("trajectory")[1],
        "belief": belief_states("trajectory", "action", "transition", "emission"),
        "policy_action": qmdp_actions(
            "belief", "transition", "expected_reward", discount=float(discount)
        ),
    }
    taken = Lut(torch.eye(num_states, device="cpu"))(ct.STATE)
    variables["state_rewards"] = _state_rewards(taken, "action", "expected_reward")
    variables["reward"] = add_noise(Ref("state_rewards"), noise_std)
    return Model(
        variables,
        outputs=["observation", "action", "reward", ct.STATE, "belief", "policy_action"],
        roles={
            "observation": "input",
            "action": "input",
            "reward": "input",
            "state": "latent",
            "belief": "latent",
            "policy_action": "target",
        },
    )


@recipe(difficulty=("num_actions", "noise_std"), budget_ms=10.0, defaults={"time": 100})
def matrix_game(*, num_actions: int = 3, noise_std: float = 0.1) -> Model:
    r"""Implement repeated zero-sum matrix games, with their equilibrium.

    Each example has its own game: the payoffs of the row player are
    standard Normal and the column player receives their opposite. At
    each step both players choose a uniform action.

    The batch has the keys ``'action'``, ``'opponent_action'`` and
    ``'reward'``, the payoff of the row player plus a Gaussian noise, of
    shape ``(num_examples, time)``, ``'strategy'``, of shape
    ``(num_examples, 2, num_actions)``, the equilibrium strategies of the
    row then the column player, computed by ``zero_sum_strategies``, and ``'payoff'``, of shape
    ``(num_examples, num_actions, num_actions)``.

    Args:
        num_actions: The number of actions of each player, from 2 to 6,
            see ``zero_sum_strategies``.
        noise_std: The standard deviation of the noise of the rewards.

    Raises:
        TypeError: if an argument has not the right type.
        ValueError: if an argument is not valid.

    Example usage:

    ```pycon

    >>> from startorch.datasets.decision import matrix_game
    >>> batch = matrix_game().sample(2, sizes={"time": 6}, rng=1)
    >>> batch["reward"].shape, batch["strategy"].shape
    (torch.Size([2, 6]), torch.Size([2, 2, 3]))

    ```
    """
    num_actions = _check_size(num_actions, "num_actions")
    validate_le(num_actions, _MAX_ACTIONS, name="num_actions")
    noise_std = validate_noise_std(noise_std)
    variables = {
        "payoff": Normal(shape=(num_actions, num_actions)),
        "action": Integer(0, num_actions, axes="time"),
        "opponent_action": Integer(0, num_actions, axes="time"),
        "value": _payoff_values("action", "opponent_action", "payoff"),
        "strategy": zero_sum_strategies("payoff"),
    }
    variables["reward"] = add_noise(Ref("value"), noise_std)
    return Model(
        variables,
        outputs=["action", "opponent_action", "reward", "strategy", "payoff"],
        roles={
            "action": "input",
            "opponent_action": "input",
            "reward": "input",
            "strategy": "target",
            "payoff": "latent",
        },
    )
