from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.datasets.timeseries import linear_gaussian_state_space

##############################################
#     Tests for linear_gaussian_state_space     #
##############################################


def test_state_space_repr() -> None:
    assert repr(linear_gaussian_state_space([[0.5]], [[1.0]])).startswith(
        "linear_gaussian_state_space("
    )


def test_state_space_values_without_noise() -> None:
    dataset = linear_gaussian_state_space(
        [[0.5, 0.0], [0.0, 1.0]], [[1.0, 2.0]], state_noise_std=0.0, observation_noise_std=0.0
    )
    batch = dataset.sample(3, sizes={"time": 4}, rng=1)
    assert objects_are_allclose(
        batch["value"], batch["state"][..., :1] + 2.0 * batch["state"][..., 1:]
    )


def test_state_space_transition_without_noise() -> None:
    dataset = linear_gaussian_state_space(
        [[0.0, 1.0], [0.0, 1.0]], [[1.0, 0.0]], state_noise_std=0.0
    )
    state = dataset.sample(3, sizes={"time": 3}, rng=1)["state"]
    assert objects_are_allclose(state[:, 1:, 0], state[:, :-1, 1])


def test_state_space_init_std() -> None:
    dataset = linear_gaussian_state_space([[1.0]], [[1.0]], state_noise_std=0.0, init_std=3.0)
    state = dataset.sample(4000, sizes={"time": 1}, rng=1)["state"]
    assert state.std().item() == pytest.approx(3.0, abs=0.1)


def test_state_space_observation_noise_std() -> None:
    batch = linear_gaussian_state_space([[0.5]], [[1.0]], observation_noise_std=2.0).sample(
        4000, sizes={"time": 3}, rng=1
    )
    assert (batch["value"] - batch["state"]).std().item() == pytest.approx(2.0, abs=0.05)


def test_state_space_deterministic() -> None:
    dataset = linear_gaussian_state_space([[0.5]], [[1.0]])
    assert objects_are_equal(
        dataset.sample(2, sizes={"time": 3}, rng=1), dataset.sample(2, sizes={"time": 3}, rng=1)
    )


def test_state_space_does_not_mutate_the_matrix() -> None:
    transition = torch.tensor([[0.5]])
    linear_gaussian_state_space(transition, [[1.0]]).sample(2, sizes={"time": 3}, rng=1)
    assert objects_are_equal(transition, torch.tensor([[0.5]]))


def test_state_space_incorrect_transition() -> None:
    with pytest.raises(ValueError, match=r"`transition` has to be a square matrix"):
        linear_gaussian_state_space([[1.0, 0.0]], [[1.0, 0.0]])


def test_state_space_incorrect_observation() -> None:
    with pytest.raises(ValueError, match=r"`observation` has to have 1 columns"):
        linear_gaussian_state_space([[0.5]], [[1.0, 0.0]])


@pytest.mark.parametrize("name", ["state_noise_std", "observation_noise_std", "init_std"])
def test_state_space_incorrect_std(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        linear_gaussian_state_space([[0.5]], [[1.0]], **{name: -1.0})
