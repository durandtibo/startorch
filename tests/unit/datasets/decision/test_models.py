from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.datasets.decision import bandit, grid_world, random_mdp
from startorch.datasets.decision.models import (
    _check_probability,
    _check_size,
    _make_grid_tables,
    _run_policy,
)

#################################
#     Tests for _check_size     #
#################################


def test_check_size() -> None:
    assert _check_size(2, "size", 2) == 2


def test_check_size_too_small() -> None:
    with pytest.raises(ValueError, match=r"size"):
        _check_size(1, "size", 2)


def test_check_size_not_an_integer() -> None:
    with pytest.raises(TypeError, match=r"size"):
        _check_size(2.5, "size")


########################################
#     Tests for _check_probability     #
########################################


def test_check_probability() -> None:
    assert _check_probability(1, "epsilon") == 1.0


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_check_probability_out_of_range(value: float) -> None:
    with pytest.raises(ValueError, match=r"epsilon"):
        _check_probability(value, "epsilon")


def test_check_probability_not_a_number() -> None:
    with pytest.raises(TypeError, match=r"epsilon"):
        _check_probability("1", "epsilon")


#################################
#     Tests for _run_policy     #
#################################


def test_run_policy_variables() -> None:
    variables = _run_policy(0.5, "transition", "policy", "start", 2)
    assert list(variables) == ["noise", "trajectory", "state", "action", "optimal_action"]


############################
#     Tests for bandit     #
############################


def test_bandit_reward_of_the_arm() -> None:
    batch = bandit(num_arms=3, noise_std=0.0).sample(2, sizes={"time": 5}, rng=1)
    assert objects_are_equal(batch["reward"], batch["mean"].gather(1, batch["action"]))


def test_bandit_optimal_action() -> None:
    batch = bandit().sample(4, sizes={"time": 1}, rng=1)
    assert objects_are_equal(batch["optimal_action"], batch["mean"].argmax(dim=1, keepdim=True))


def test_bandit_incorrect_num_arms() -> None:
    with pytest.raises(ValueError, match=r"num_arms"):
        bandit(num_arms=1)


def test_bandit_incorrect_noise_std() -> None:
    with pytest.raises(ValueError, match=r"noise_std"):
        bandit(noise_std=-1.0)


###############################
#     Tests for random_mdp     #
###############################


def test_random_mdp_reward_of_the_pair() -> None:
    batch = random_mdp(num_states=3, num_actions=2).sample(2, sizes={"time": 5}, rng=1)
    examples = torch.arange(2).unsqueeze(1)
    expected = batch["expected_reward"][examples, batch["state"], batch["action"]]
    assert objects_are_allclose(batch["reward"], expected)


def test_random_mdp_optimal_policy_without_exploration() -> None:
    batch = random_mdp(epsilon=0.0).sample(3, sizes={"time": 20}, rng=1)
    assert objects_are_equal(batch["action"], batch["optimal_action"])


def test_random_mdp_without_discount_is_greedy() -> None:
    batch = random_mdp(discount=0.0).sample(2, sizes={"time": 10}, rng=1)
    best = batch["expected_reward"].argmax(dim=2)
    assert objects_are_equal(batch["optimal_action"], best.gather(1, batch["state"]))


def test_random_mdp_noise() -> None:
    batch = random_mdp(noise_std=1.0, epsilon=0.0, discount=0.0).sample(
        1, sizes={"time": 10}, rng=1
    )
    expected = batch["expected_reward"].amax(dim=2).gather(1, batch["state"])
    assert not torch.allclose(batch["reward"], expected)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("num_states", 1),
        ("num_actions", 1),
        ("discount", 2.0),
        ("epsilon", 2.0),
        ("noise_std", -1.0),
    ],
)
def test_random_mdp_incorrect_value(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        random_mdp(**{name: value})


###############################
#     Tests for grid_world     #
###############################


def test_grid_world_optimal_path_reaches_the_goal() -> None:
    # 4 moves are enough in a 3 x 3 grid
    batch = grid_world(size=3, epsilon=0.0).sample(20, sizes={"time": 5}, rng=1)
    assert objects_are_equal(batch["state"][:, -1], batch["goal"])


def test_grid_world_reward_on_the_goal() -> None:
    batch = grid_world(size=3).sample(5, sizes={"time": 20}, rng=1)
    assert objects_are_equal(
        batch["reward"], (batch["state"] == batch["goal"].unsqueeze(1)).float()
    )


def test_make_grid_tables_next_cells() -> None:
    transition, _ = _make_grid_tables(2)
    # stay, up, down, left and right from the top left cell
    assert objects_are_equal(transition[0].argmax(dim=1), torch.tensor([0, 0, 2, 0, 1]))


def test_make_grid_tables_policy() -> None:
    _, policy = _make_grid_tables(2)
    assert objects_are_equal(
        policy, torch.tensor([[0, 3, 1, 1], [4, 0, 1, 1], [2, 2, 0, 3], [2, 2, 4, 0]])
    )


def test_grid_world_incorrect_size() -> None:
    with pytest.raises(ValueError, match=r"size"):
        grid_world(size=1)


def test_grid_world_incorrect_epsilon() -> None:
    with pytest.raises(ValueError, match=r"epsilon"):
        grid_world(epsilon=-1.0)
