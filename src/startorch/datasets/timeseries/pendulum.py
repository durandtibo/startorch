r"""Contain the double pendulum."""

from __future__ import annotations

__all__ = ["DoublePendulumStep", "double_pendulum"]

import math

import torch
from coola.validation import validate_finite, validate_gt, validate_range
from typing_extensions import override

from startorch import constants as ct
from startorch.core.expr import Ref
from startorch.core.factory import recipe
from startorch.core.model import Model
from startorch.datasets.base import add_noise
from startorch.laws import Uniform
from startorch.ops import Concat
from startorch.processes import Scan, prev
from startorch.processes.ode import ODEStep
from startorch.utils.validation import validate_noise_std


class DoublePendulumStep(ODEStep):
    r"""Implement a time step of a frictionless double pendulum, whose
    states are ``(angle1, angle2, velocity1, velocity2)``.

    The angles are measured from the vertical, and are not wrapped.

    Args:
        mass1: The mass of the first pendulum.
        mass2: The mass of the second pendulum.
        length1: The length of the first pendulum.
        length2: The length of the second pendulum.
        gravity: The acceleration of gravity.
        dt: The time of a step.

    Example usage:

    ```pycon

    >>> import torch
    >>> from startorch.datasets.timeseries.pendulum import DoublePendulumStep
    >>> step = DoublePendulumStep(
    ...     mass1=1.0, mass2=1.0, length1=1.0, length2=1.0, gravity=9.81, dt=0.01
    ... )
    >>> step.apply(torch.zeros(4))
    tensor([0., 0., 0., 0.])

    ```
    """

    def __init__(
        self,
        *,
        mass1: float,
        mass2: float,
        length1: float,
        length2: float,
        gravity: float,
        dt: float,
    ) -> None:
        super().__init__(dt=dt)
        self._mass1 = mass1
        self._mass2 = mass2
        self._length1 = length1
        self._length2 = length2
        self._gravity = gravity

    @override
    def derivative(self, state: torch.Tensor) -> torch.Tensor:
        angle1, angle2, velocity1, velocity2 = state.unbind(dim=-1)
        m1, m2, l1, l2, g = (
            self._mass1,
            self._mass2,
            self._length1,
            self._length2,
            self._gravity,
        )
        # the products and sums are fused and in place, as a step is computed many times
        delta = angle1 - angle2
        sine, cosine = torch.sin(delta), torch.cos(delta)
        denominator = torch.cos(2.0 * delta).mul_(-m2).add_(2.0 * m1 + m2)
        square1, square2 = velocity1 * velocity1, velocity2 * velocity2
        # -g (2 m1 + m2) sin(a1) - m2 g sin(a1 - 2 a2) - 2 sin(d) m2 (v2^2 l2 + v1^2 l1 cos(d))
        inner = torch.mul(square2, l2).addcmul_(square1, cosine, value=l1)
        acceleration1 = (
            torch.sin(angle1)
            .mul_(-g * (2.0 * m1 + m2))
            .add_(torch.sub(angle1, angle2, alpha=2.0).sin_(), alpha=-m2 * g)
            .addcmul_(sine, inner, value=-2.0 * m2)
            .div_(denominator)
            .div_(l1)
        )
        # 2 sin(d) (v1^2 l1 (m1 + m2) + g (m1 + m2) cos(a1) + v2^2 l2 m2 cos(d))
        acceleration2 = (
            torch.mul(square1, l1 * (m1 + m2))
            .add_(torch.cos(angle1), alpha=g * (m1 + m2))
            .addcmul_(square2, cosine, value=l2 * m2)
            .mul_(sine)
            .mul_(2.0)
            .div_(denominator)
            .div_(l2)
        )
        return torch.stack([velocity1, velocity2, acceleration1, acceleration2], dim=-1)


@recipe(difficulty=("max_angle", "noise_std"), budget_ms=100.0, defaults={"time": 100})
def double_pendulum(
    *,
    mass1: float = 1.0,
    mass2: float = 1.0,
    length1: float = 1.0,
    length2: float = 1.0,
    gravity: float = 9.81,
    max_angle: float = math.pi,
    dt: float = 0.01,
    noise_std: float = 0.0,
) -> Model:
    r"""Implement trajectories of a frictionless double pendulum, a
    chaotic system.

    The two pendulums start at rest, with angles uniform in
    ``[-max_angle, max_angle)``. The equations of motion are integrated
    with the 4th order Runge-Kutta method. The key ``value`` has the shape
    ``(num_examples, length, 4)``: the two angles, which are not wrapped,
    and the two angular velocities, after ``1, ..., length`` steps.

    Args:
        mass1: The mass of the first pendulum, greater than 0.
        mass2: The mass of the second pendulum, greater than 0.
        length1: The length of the first pendulum, greater than 0.
        length2: The length of the second pendulum, greater than 0.
        gravity: The acceleration of gravity, greater than 0.
        max_angle: The largest initial angle, in ``[0, pi]``.
        dt: The time between two steps, greater than 0.
        noise_std: The standard deviation of the observation noise.

    Raises:
        TypeError: if a parameter is not a number.
        ValueError: if a parameter is not valid, or at sampling if the
            trajectories diverge.

    Example usage:

    ```pycon

    >>> from startorch.datasets.timeseries import double_pendulum
    >>> double_pendulum().sample(2, sizes={"time": 5}, rng=1)["value"].shape
    torch.Size([2, 5, 4])

    ```
    """
    args = {
        "mass1": mass1,
        "mass2": mass2,
        "length1": length1,
        "length2": length2,
        "gravity": gravity,
        "dt": dt,
    }
    for name, value in args.items():
        validate_finite(value, name=name)
        validate_gt(value, 0, name=name)
    validate_finite(max_angle, name="max_angle")
    validate_range(max_angle, 0.0, math.pi, name="max_angle")
    max_angle = float(max_angle)
    noise_std = validate_noise_std(noise_std)
    step = DoublePendulumStep(
        mass1=mass1, mass2=mass2, length1=length1, length2=length2, gravity=gravity, dt=dt
    )
    angles = Uniform(-max_angle, max_angle, shape=(2,))
    variables = {
        "angles": angles,
        "start": Concat()("angles", torch.zeros(2, device="cpu")),
        "state": Scan(init={"x": Ref("start")}, step={"x": step(prev("x"))}, output="x"),
        ct.VALUE: add_noise(Ref("state"), noise_std, (4,)),
    }
    return Model(variables, outputs=[ct.VALUE], roles={"value": "target"})
