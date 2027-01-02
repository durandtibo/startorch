from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.datasets.decision import contextual_bandit, matrix_game, partially_observed_mdp
from startorch.datasets.decision.tasks import (
    _check_size,
    _payoff_values,
    _sample_index,
    _solve_games,
    _solve_supports,
    _state_rewards,
    arm_means,
    belief_states,
    pomdp_trajectory,
    qmdp_actions,
    zero_sum_strategies,
)

#################################
#     Tests for _check_size     #
#################################


def test_check_size() -> None:
    assert _check_size(3, "size") == 3


def test_check_size_too_small() -> None:
    with pytest.raises(ValueError, match=r"size"):
        _check_size(1, "size")


###############################
#     Tests for arm_means     #
###############################


def test_arm_means() -> None:
    means = arm_means.apply(torch.tensor([[[2.0]]]), torch.tensor([[[[1.0], [-1.0]]]]))
    assert means.tolist() == [[[2.0, -2.0]]]


###################################
#     Tests for _sample_index     #
###################################


@pytest.mark.parametrize(("uniform", "index"), [(0.1, 0), (0.5, 1), (0.999, 1)])
def test_sample_index(uniform: float, index: int) -> None:
    assert _sample_index(torch.tensor([0.25, 0.75]), torch.tensor(uniform)).item() == index


######################################
#     Tests for pomdp_trajectory     #
######################################


def test_pomdp_trajectory_without_steps() -> None:
    result = pomdp_trajectory.apply(
        torch.zeros(1, 0, 2),
        torch.zeros(1, 0).long(),
        torch.zeros(1, 0, 2, 2, 2),
        torch.zeros(1, 0, 2, 2),
    )
    assert result.shape == (1, 0, 2)


def test_pomdp_trajectory_follows_the_transitions() -> None:
    swap = torch.tensor([[[0.0, 1.0]], [[1.0, 0.0]]]).expand(1, 3, 2, 1, 2)
    result = pomdp_trajectory.apply(
        torch.full((1, 3, 2), 0.25),
        torch.zeros(1, 3).long(),
        swap,
        torch.eye(2).expand(1, 3, 2, 2),
    )
    assert result.tolist() == [[[0, 0], [1, 1], [0, 0]]]


###################################
#     Tests for belief_states     #
###################################


def test_belief_states_two_observations() -> None:
    stay = torch.eye(2).reshape(2, 1, 2).expand(1, 2, 2, 1, 2)
    emission = torch.tensor([[0.75, 0.25], [0.25, 0.75]]).expand(1, 2, 2, 2)
    beliefs = belief_states.apply(
        torch.tensor([[[0, 0], [0, 0]]]), torch.zeros(1, 2).long(), stay, emission
    )
    assert objects_are_allclose(beliefs, torch.tensor([[[0.75, 0.25], [0.9, 0.1]]]))


def test_belief_states_without_steps() -> None:
    beliefs = belief_states.apply(
        torch.zeros(1, 0, 2).long(),
        torch.zeros(1, 0).long(),
        torch.zeros(1, 0, 2, 1, 2),
        torch.zeros(1, 0, 2, 2),
    )
    assert beliefs.shape == (1, 0, 2)


##################################
#     Tests for qmdp_actions     #
##################################


def test_qmdp_actions() -> None:
    stay = torch.eye(2).reshape(2, 1, 2).repeat(1, 2, 1).expand(1, 1, 2, 2, 2)
    reward = torch.eye(2).expand(1, 1, 2, 2)
    actions = qmdp_actions.apply(torch.tensor([[[0.8, 0.2]]]), stay, reward, discount=0.5)
    assert actions.tolist() == [[0]]


def test_qmdp_actions_without_steps() -> None:
    actions = qmdp_actions.apply(
        torch.zeros(1, 0, 2),
        torch.zeros(1, 0, 2, 2, 2),
        torch.zeros(1, 0, 2, 2),
        discount=0.5,
    )
    assert actions.shape == (1, 0)


#########################################
#     Tests for zero_sum_strategies     #
#########################################


def exploitability(payoff: torch.Tensor, strategies: torch.Tensor) -> torch.Tensor:
    r"""Compute what the best deviations of the two players gain."""
    gains = (payoff @ strategies[:, 1, :, None]).squeeze(-1)
    losses = (strategies[:, 0, None, :] @ payoff).squeeze(1)
    return gains.amax(dim=-1) - losses.amin(dim=-1)


def test_zero_sum_strategies_dominant_action() -> None:
    strategies = zero_sum_strategies.apply(torch.tensor([[[2.0, 1.0], [0.0, -1.0]]]))
    assert objects_are_equal(strategies, torch.tensor([[[1.0, 0.0], [0.0, 1.0]]]))


def test_zero_sum_strategies_mixed_equilibrium() -> None:
    # the equilibrium of [[3, -1], [-2, 1]] is (3/7, 4/7) and (2/7, 5/7)
    strategies = zero_sum_strategies.apply(torch.tensor([[[3.0, -1.0], [-2.0, 1.0]]]))
    assert objects_are_allclose(
        strategies,
        torch.tensor([[[0.42857143, 0.57142857], [0.28571429, 0.71428571]]]),
    )


@pytest.mark.parametrize("num_actions", [2, 3, 6])
def test_zero_sum_strategies_is_exact(num_actions: int) -> None:
    generator = torch.Generator().manual_seed(1)
    payoff = torch.randn(16, num_actions, num_actions, dtype=torch.float64, generator=generator)
    assert exploitability(payoff, zero_sum_strategies.apply(payoff)).max() < 1e-9


def test_zero_sum_strategies_degenerate_game() -> None:
    assert objects_are_equal(
        zero_sum_strategies.apply(torch.zeros(1, 2, 2)),
        torch.tensor([[[1.0, 0.0], [1.0, 0.0]]]),
    )


def test_zero_sum_strategies_more_games_than_a_chunk() -> None:
    payoff = torch.tensor([[2.0, 1.0], [0.0, -1.0]]).expand(300, 2, 2)
    expected = torch.tensor([[1.0, 0.0], [0.0, 1.0]]).expand(300, 2, 2)
    assert objects_are_equal(zero_sum_strategies.apply(payoff), expected)


def test_zero_sum_strategies_empty_batch() -> None:
    assert zero_sum_strategies.apply(torch.zeros(0, 3, 3)).shape == (0, 2, 3)


def test_zero_sum_strategies_does_not_change_the_payoff() -> None:
    payoff = torch.tensor([[[3.0, -1.0], [-2.0, 1.0]]])
    zero_sum_strategies.apply(payoff)
    assert objects_are_equal(payoff, torch.tensor([[[3.0, -1.0], [-2.0, 1.0]]]))


def test_zero_sum_strategies_payoff_not_finite() -> None:
    strategies = zero_sum_strategies.apply(torch.full((1, 2, 2), torch.nan))
    assert strategies.isnan().all()


@pytest.mark.parametrize("shape", [(1, 7, 7), (1, 2, 3)])
def test_zero_sum_strategies_incorrect_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match=r"square with at most 6 actions"):
        zero_sum_strategies.apply(torch.zeros(shape))


##################################
#     Tests for _solve_games     #
##################################


def test_solve_games() -> None:
    payoff = torch.tensor([[[3.0, -1.0], [-2.0, 1.0]]], dtype=torch.float64)
    assert objects_are_allclose(
        _solve_games(payoff),
        torch.tensor(
            [[[0.42857142857142855, 0.5714285714285714], [0.2857142857142857, 0.7142857142857143]]],
            dtype=torch.float64,
        ),
    )


#####################################
#     Tests for _solve_supports     #
#####################################


def test_solve_supports_of_one_action() -> None:
    payoff = torch.tensor([[[2.0, 1.0], [0.0, -1.0]]], dtype=torch.float64)
    strategies, gap = _solve_supports(payoff, 1)
    # the pairs (0, 0), (0, 1), (1, 0) and (1, 1): only the second is an equilibrium
    assert objects_are_equal(
        (strategies.shape, gap),
        (torch.Size([1, 4, 2, 2]), torch.tensor([[1.0, 0.0, 3.0, 2.0]], dtype=torch.float64)),
    )


def test_solve_supports_without_strategies() -> None:
    # the only pair of supports of 2 actions gives negative weights
    payoff = torch.tensor([[[2.0, 1.0], [0.0, -1.0]]], dtype=torch.float64)
    assert _solve_supports(payoff, 2)[1].isinf().all()


####################################
#     Tests for _payoff_values     #
####################################


def test_payoff_values() -> None:
    payoff = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    values = _payoff_values.apply(torch.tensor([[1]]), torch.tensor([[0]]), payoff)
    assert values.tolist() == [[3.0]]


####################################
#     Tests for _state_rewards     #
####################################


def test_state_rewards() -> None:
    reward = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    values = _state_rewards.apply(torch.tensor([[[0.0, 1.0]]]), torch.tensor([[1]]), reward)
    assert values.tolist() == [[4.0]]


#######################################
#     Tests for contextual_bandit     #
#######################################


def test_contextual_bandit_optimal_action() -> None:
    batch = contextual_bandit(noise_std=0.0).sample(4, sizes={"time": 5}, rng=1, keep="all")
    assert objects_are_equal(batch["optimal_action"], batch["means"].argmax(dim=-1))


def test_contextual_bandit_reward() -> None:
    batch = contextual_bandit(noise_std=0.0).sample(4, sizes={"time": 5}, rng=1, keep="all")
    expected = batch["means"].gather(-1, batch["action"].unsqueeze(-1)).squeeze(-1)
    assert objects_are_allclose(batch["reward"], expected)


@pytest.mark.parametrize("name", ["num_arms", "feature_size", "noise_std"])
def test_contextual_bandit_incorrect(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        contextual_bandit(**{name: -1})


############################################
#     Tests for partially_observed_mdp     #
############################################


def test_partially_observed_mdp_belief_is_calibrated() -> None:
    batch = partially_observed_mdp().sample(2000, sizes={"time": 5}, rng=1)
    probability = batch["belief"].gather(-1, batch["state"].unsqueeze(-1))
    # the mean probability of the true state is the mean squared norm of the belief
    expected = batch["belief"].square().sum(dim=-1)
    assert probability.mean().item() == pytest.approx(expected.mean().item(), abs=0.02)


def test_partially_observed_mdp_reward() -> None:
    batch = partially_observed_mdp().sample(2, sizes={"time": 5}, rng=1, keep="all")
    expected = batch["expected_reward"][0][batch["state"][0], batch["action"][0]]
    assert objects_are_allclose(batch["reward"][0], expected)


@pytest.mark.parametrize(
    "name", ["num_states", "num_actions", "num_observations", "discount", "noise_std"]
)
def test_partially_observed_mdp_incorrect(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        partially_observed_mdp(**{name: -1})


#################################
#     Tests for matrix_game     #
#################################


def test_matrix_game_reward() -> None:
    batch = matrix_game(noise_std=0.0).sample(2, sizes={"time": 5}, rng=1)
    expected = batch["payoff"][0][batch["action"][0], batch["opponent_action"][0]]
    assert objects_are_equal(batch["reward"][0], expected)


def test_matrix_game_strategies_sum_to_one() -> None:
    strategy = matrix_game().sample(4, sizes={"time": 1}, rng=1)["strategy"]
    assert objects_are_allclose(strategy.sum(dim=-1), torch.ones(4, 2))


def test_matrix_game_too_many_actions() -> None:
    with pytest.raises(ValueError, match=r"num_actions"):
        matrix_game(num_actions=7)


@pytest.mark.parametrize("name", ["num_actions", "noise_std"])
def test_matrix_game_incorrect(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        matrix_game(**{name: -1})
