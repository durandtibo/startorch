from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.datasets.decision.ops import OptimalPolicy, Rollout

# the action 0 goes to the state 0 and the action 1 to the state 1
TRANSITION = torch.eye(2).expand(1, 2, 2, 2)

###################################
#     Tests for OptimalPolicy     #
###################################


def test_optimal_policy_apply() -> None:
    reward = torch.tensor([[[0.0, 0.0], [0.0, 1.0]]])
    assert objects_are_equal(OptimalPolicy().apply(TRANSITION, reward), torch.tensor([[1, 1]]))


def test_optimal_policy_apply_without_discount_is_greedy() -> None:
    reward = torch.tensor([[[0.5, 0.0], [0.0, 1.0]]])
    policy = OptimalPolicy(discount=0.0).apply(TRANSITION, reward)
    assert objects_are_equal(policy, torch.tensor([[0, 1]]))


def test_optimal_policy_apply_ties_give_the_first_action() -> None:
    policy = OptimalPolicy().apply(TRANSITION, torch.zeros(1, 2, 2))
    assert objects_are_equal(policy, torch.tensor([[0, 0]]))


def test_optimal_policy_apply_no_example() -> None:
    policy = OptimalPolicy().apply(torch.empty(0, 2, 2, 2), torch.empty(0, 2, 2))
    assert policy.shape == (0, 2)


def test_optimal_policy_infer() -> None:
    var = OptimalPolicy().infer(Var("float", (4, 3, 4)), Var("float", (4, 3)))
    assert var == Var("int", (4,), categories=3)


@pytest.mark.parametrize("kwargs", [{"discount": -0.1}, {"discount": 1.1}, {"num_iterations": 0}])
def test_optimal_policy_incorrect_value(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        OptimalPolicy(**kwargs)


@pytest.mark.parametrize("name", ["discount", "num_iterations"])
def test_optimal_policy_incorrect_type(name: str) -> None:
    with pytest.raises(TypeError, match=name):
        OptimalPolicy(**{name: "1"})


#############################
#     Tests for Rollout     #
#############################


def test_rollout_apply_policy() -> None:
    output = Rollout(epsilon=0.0).apply(
        torch.zeros(1, 3, 3), TRANSITION, torch.tensor([[1, 0]]), torch.tensor([0])
    )
    assert objects_are_equal(output, torch.tensor([[[0, 1], [1, 0], [0, 1]]]))


def test_rollout_apply_uniform_actions() -> None:
    noise = torch.tensor([[[0.0, 0.9, 0.5], [0.0, 0.1, 0.5]]])
    output = Rollout(epsilon=1.0).apply(
        noise, TRANSITION, torch.tensor([[0, 0]]), torch.tensor([0])
    )
    assert objects_are_equal(output, torch.tensor([[[0, 1], [1, 0]]]))


def test_rollout_apply_next_state_follows_the_probabilities() -> None:
    transition = torch.tensor([0.25, 0.75]).expand(1, 2, 2, 2)
    noise = torch.tensor([[[0.0, 0.0, 0.2], [0.0, 0.0, 0.3], [0.0, 0.0, 0.0]]])
    output = Rollout(epsilon=0.0).apply(
        noise, transition, torch.tensor([[0, 0]]), torch.tensor([1])
    )
    assert objects_are_equal(output[..., 0], torch.tensor([[1, 0, 1]]))


def test_rollout_apply_no_step() -> None:
    output = Rollout(epsilon=0.0).apply(
        torch.zeros(1, 0, 3), TRANSITION, torch.tensor([[1, 0]]), torch.tensor([0])
    )
    assert output.shape == (1, 0, 2)


def test_rollout_axis() -> None:
    assert Rollout(epsilon=0.5).axis == "time"


def test_rollout_infer() -> None:
    var = Rollout(epsilon=0.5).infer(
        Var("float", (3,)), Var("float", (2, 2, 2)), Var("int", (2,)), Var("int")
    )
    assert var == Var("int", (2,))


@pytest.mark.parametrize("epsilon", [-0.1, 1.1])
def test_rollout_incorrect_epsilon(epsilon: float) -> None:
    with pytest.raises(ValueError, match=r"epsilon"):
        Rollout(epsilon=epsilon)


def test_rollout_incorrect_epsilon_type() -> None:
    with pytest.raises(TypeError, match=r"epsilon"):
        Rollout(epsilon="0")
