from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch.queries import kalman_filter

A = torch.tensor([[0.9, 0.2], [0.0, 0.7]])
H = torch.tensor([[1.0, 0.5]])


def joint_posterior(values: torch.Tensor, step: int) -> tuple[torch.Tensor, torch.Tensor]:
    r"""Condition the joint Gaussian of the states and of the values of
    the first steps, and return the distribution of the last state."""
    covariances = []
    covariance = torch.eye(2) * 4.0
    for _ in range(step + 1):
        covariance = A @ covariance @ A.T + 0.09 * torch.eye(2)
        covariances.append(covariance)
    powers = [torch.matrix_power(A, k) for k in range(step + 1)]
    # the covariance of the states of the steps s and t
    states = [
        [
            powers[s - t] @ covariances[t] if s >= t else covariances[s] @ powers[t - s].T
            for t in range(step + 1)
        ]
        for s in range(step + 1)
    ]
    observed = torch.cat(
        [torch.cat([H @ c @ H.T for c in row], dim=1) for row in states]
    ) + 0.25 * torch.eye(step + 1)
    cross = torch.cat([c @ H.T for c in states[step]], dim=1)
    gain = cross @ torch.linalg.inv(observed)
    return gain @ values[: step + 1, 0], states[step][step] - gain @ cross.T


###################################
#     Tests for kalman_filter     #
###################################


@pytest.fixture
def values() -> torch.Tensor:
    return torch.tensor([[[0.5], [-1.0], [2.0], [0.3]]])


def run(values: torch.Tensor) -> tuple:
    return kalman_filter(
        values,
        transition=A,
        observation=H,
        state_noise_std=0.3,
        observation_noise_std=0.5,
        init_std=2.0,
    )


@pytest.mark.parametrize("step", [0, 1, 3])
def test_kalman_filter_mean_as_joint_gaussian(values: torch.Tensor, step: int) -> None:
    assert objects_are_allclose(
        run(values).mean[0, step], joint_posterior(values[0], step)[0], atol=1e-4
    )


@pytest.mark.parametrize("step", [0, 3])
def test_kalman_filter_covariance_as_joint_gaussian(values: torch.Tensor, step: int) -> None:
    assert objects_are_allclose(
        run(values).covariance[step], joint_posterior(values[0], step)[1], atol=1e-4
    )


def test_kalman_filter_log_likelihood() -> None:
    result = kalman_filter(
        torch.zeros(1, 1, 1),
        transition=[[1.0]],
        observation=[[1.0]],
        state_noise_std=0.0,
        observation_noise_std=1.0,
        init_std=1.0,
    )
    # log N(0; 0, 2)
    assert objects_are_allclose(result.log_likelihood, torch.tensor([-1.2655121]))


def test_kalman_filter_without_steps() -> None:
    assert run(torch.zeros(2, 0, 1)).mean.shape == (2, 0, 2)


def test_kalman_filter_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"values"):
        run([[[1.0]]])


def test_kalman_filter_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"do not match"):
        run(torch.zeros(1, 2, 3))


def test_kalman_filter_without_observation_noise() -> None:
    with pytest.raises(ValueError, match=r"observation_noise_std"):
        kalman_filter(
            torch.zeros(1, 1, 1),
            transition=[[1.0]],
            observation=[[1.0]],
            observation_noise_std=0.0,
        )
