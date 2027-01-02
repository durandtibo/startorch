r"""Contain the Kalman filter of a linear Gaussian state space."""

from __future__ import annotations

__all__ = ["KalmanEstimate", "kalman_filter"]

import math
from typing import TYPE_CHECKING, NamedTuple

import torch
from coola.validation import validate_finite, validate_ge, validate_gt, validate_isinstance

from startorch.utils.tensor import to_data_tensor
from startorch.utils.validation import validate_all_finite, validate_ndim

if TYPE_CHECKING:
    from collections.abc import Sequence


class KalmanEstimate(NamedTuple):
    r"""Implement the Gaussian distribution of the states of a Kalman
    filter.

    Args:
        mean: The mean of the state of each step, of shape
            ``(num_examples, length, state_size)``.
        covariance: Its covariance, the same for all the examples, of
            shape ``(length, state_size, state_size)``.
        log_likelihood: The log density of the values of each example,
            of shape ``(num_examples,)``.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.queries.kalman import KalmanEstimate
    >>> KalmanEstimate(torch.zeros(1, 2, 1), torch.ones(2, 1, 1), torch.zeros(1)).mean.shape
    torch.Size([1, 2, 1])

    ```
    """

    mean: torch.Tensor
    covariance: torch.Tensor
    log_likelihood: torch.Tensor


def kalman_filter(
    values: torch.Tensor,
    *,
    transition: torch.Tensor | Sequence[Sequence[float]],
    observation: torch.Tensor | Sequence[Sequence[float]],
    state_noise_std: float = 0.1,
    observation_noise_std: float = 0.1,
    init_std: float = 1.0,
) -> KalmanEstimate:
    r"""Compute the exact distribution of the states of a linear Gaussian
    state space given the values up to each step.

    The arguments describe the model of
    ``datasets.timeseries.linear_gaussian_state_space``.

    Args:
        values: The observed values, of shape
            ``(num_examples, length, observation_size)``.
        transition: The matrix of shape ``(state_size, state_size)``.
        observation: The matrix of shape
            ``(observation_size, state_size)``.
        state_noise_std: The standard deviation of the noise of the
            state, non-negative.
        observation_noise_std: The standard deviation of the noise of
            the observations, greater than 0.
        init_std: The standard deviation of the state before the first
            step, greater than 0.

    Returns:
        The means and covariances of the states, and the log density of
            the values.

    Raises:
        TypeError: if ``values`` is not a tensor or a standard deviation
            is not a number.
        ValueError: if a shape does not match, a value is not finite or
            a standard deviation is not valid.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.queries import kalman_filter
    >>> estimate = kalman_filter(
    ...     torch.zeros(2, 5, 1), transition=[[1.0]], observation=[[1.0]]
    ... )
    >>> estimate.mean.shape, estimate.covariance.shape
    (torch.Size([2, 5, 1]), torch.Size([5, 1, 1]))

    ```
    """
    validate_isinstance(values, torch.Tensor, name="values")
    validate_ndim(values, 3, "values")
    matrices = {}
    for name, value in (("transition", transition), ("observation", observation)):
        matrix = to_data_tensor(value).to(dtype=values.dtype, device=values.device)
        validate_ndim(matrix, 2, name)
        validate_all_finite(matrix, name)
        matrices[name] = matrix
    transition, observation = matrices["transition"], matrices["observation"]
    observation_size, size = observation.shape
    if transition.shape != (size, size) or values.shape[2] != observation_size:
        msg = (
            "`values`, `transition` and `observation` have shapes that do not match: "
            f"{tuple(values.shape)}, {tuple(transition.shape)} and {tuple(observation.shape)}"
        )
        raise ValueError(msg)
    validate_finite(state_noise_std, name="state_noise_std")
    validate_ge(state_noise_std, 0, name="state_noise_std")
    validate_finite(observation_noise_std, name="observation_noise_std")
    validate_gt(observation_noise_std, 0, name="observation_noise_std")
    validate_finite(init_std, name="init_std")
    validate_gt(init_std, 0, name="init_std")
    eye = torch.eye(size, dtype=values.dtype, device=values.device)
    state_noise = float(state_noise_std) ** 2 * eye
    noise = float(observation_noise_std) ** 2 * torch.eye(
        observation_size, dtype=values.dtype, device=values.device
    )
    num_examples, length = values.shape[:2]
    mean = values.new_zeros(num_examples, size)
    covariance = float(init_std) ** 2 * eye
    means = values.new_zeros(num_examples, length, size)
    covariances = values.new_zeros(length, size, size)
    log_likelihood = values.new_zeros(num_examples)
    for t in range(length):
        mean = mean @ transition.T
        covariance = transition @ covariance @ transition.T + state_noise
        cross = covariance @ observation.T
        innovation_covariance = observation @ cross + noise
        factor = torch.linalg.cholesky(innovation_covariance)
        innovation = values[:, t] - mean @ observation.T
        solved = torch.cholesky_solve(innovation.T, factor).T
        log_likelihood -= (
            0.5 * ((innovation * solved).sum(dim=1) + observation_size * math.log(2 * math.pi))
            + factor.diagonal().log().sum()
        )
        gain = torch.cholesky_solve(cross.T, factor).T
        mean = mean + innovation @ gain.T
        # the form that stays symmetric and positive
        correction = eye - gain @ observation
        covariance = correction @ covariance @ correction.T + gain @ noise @ gain.T
        means[:, t] = mean
        covariances[t] = covariance
    return KalmanEstimate(means, covariances, log_likelihood)
