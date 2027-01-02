r"""Contain the linear Gaussian state space model."""

from __future__ import annotations

__all__ = ["LinearGaussianStateSpace"]

from typing import TYPE_CHECKING, ClassVar

import torch
from coola.validation import validate_finite, validate_ge, validate_gt
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import Constant, Ref
from startorch.datasets.base import DatasetModel, add_noise
from startorch.laws import Normal
from startorch.processes import Scan, prev
from startorch.utils.tensor import to_data_tensor
from startorch.utils.validation import validate_all_finite, validate_ndim

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence


class LinearGaussianStateSpace(DatasetModel):
    r"""Implement the linear Gaussian state space model, with the true
    states, the model that the Kalman filter solves.

    ``state[t] = transition @ state[t-1] + state_noise_std * w[t]`` and
    ``value[t] = observation @ state[t] + observation_noise_std * v[t]``
    with standard Normal values ``w`` and ``v``. The state before the
    first step is drawn from ``Normal(0, init_std)``. The key ``state``
    has the shape ``(num_examples, length, state_size)`` and ``value``
    ``(num_examples, length, observation_size)``.

    Args:
        transition: The matrix of shape ``(state_size, state_size)``.
        observation: The matrix of shape
            ``(observation_size, state_size)``.
        state_noise_std: The standard deviation of the noise of the
            state, non-negative.
        observation_noise_std: The standard deviation of the noise of
            the observations, non-negative.
        init_std: The standard deviation of the state before the first
            step, greater than 0.

    Raises:
        TypeError: if a standard deviation is not a number.
        ValueError: if a matrix has not the expected shape or is not
            finite, a standard deviation is not valid, or at sampling if
            the values diverge.

    Example usage:

    ```pycon

    >>> from startorch.datasets.timeseries import LinearGaussianStateSpace
    >>> dataset = LinearGaussianStateSpace([[1.0, 1.0], [0.0, 1.0]], [[1.0, 0.0]])
    >>> batch = dataset.sample(2, sizes={"time": 5}, rng=1)
    >>> batch["value"].shape, batch["state"].shape
    (torch.Size([2, 5, 1]), torch.Size([2, 5, 2]))

    ```
    """

    roles: ClassVar[Mapping[str, str]] = {ct.VALUE: "input", ct.STATE: "target"}

    def __init__(
        self,
        transition: torch.Tensor | Sequence[Sequence[float]],
        observation: torch.Tensor | Sequence[Sequence[float]],
        *,
        state_noise_std: float = 0.1,
        observation_noise_std: float = 0.1,
        init_std: float = 1.0,
    ) -> None:
        matrices = {}
        for name, value in (("transition", transition), ("observation", observation)):
            matrix = to_data_tensor(value).to(dtype=torch.float32, device="cpu", copy=True)
            validate_ndim(matrix, 2, name)
            validate_all_finite(matrix, name)
            matrices[name] = matrix
        size = matrices["transition"].shape[0]
        if matrices["transition"].shape != (size, size):
            msg = (
                "`transition` has to be a square matrix "
                f"(received {tuple(matrices['transition'].shape)})"
            )
            raise ValueError(msg)
        if matrices["observation"].shape[1] != size:
            msg = (
                f"`observation` has to have {size} columns, as the state "
                f"(received {tuple(matrices['observation'].shape)})"
            )
            raise ValueError(msg)
        for name, value in (
            ("state_noise_std", state_noise_std),
            ("observation_noise_std", observation_noise_std),
        ):
            validate_finite(value, name=name)
            validate_ge(value, 0, name=name)
        validate_finite(init_std, name="init_std")
        validate_gt(init_std, 0, name="init_std")
        super().__init__(
            **matrices,
            state_noise_std=float(state_noise_std),
            observation_noise_std=float(observation_noise_std),
            init_std=float(init_std),
        )

    @override
    def _define(self) -> tuple[Mapping[str, object], Sequence[str]]:
        dtype = torch.get_default_dtype()
        transition = self._args["transition"].to(dtype)
        observation = self._args["observation"].to(dtype)
        observation_size, size = observation.shape
        noise = float(self._args["state_noise_std"]) * Normal(shape=(size,))
        variables = {
            ct.STATE: Scan(
                init={"x": Normal(std=self._args["init_std"], shape=(size,))},
                step={"x": prev("x") @ Constant(transition.T) + noise},
                output="x",
            ),
            ct.VALUE: add_noise(
                Ref(ct.STATE) @ Constant(observation.T),
                float(self._args["observation_noise_std"]),
                (observation_size,),
            ),
        }
        return variables, [ct.VALUE, ct.STATE]
