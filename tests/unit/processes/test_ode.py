from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.core import Var
from startorch.ops import Neg
from startorch.processes import ODE
from startorch.processes.ode import ODEStep, _OpStep


class Growth(ODEStep):
    def derivative(self, state: torch.Tensor) -> torch.Tensor:
        return state


#############################
#     Tests for ODEStep     #
#############################


def test_ode_step_apply() -> None:
    assert Growth(dt=0.1).apply(torch.ones(1)).item() == pytest.approx(math.exp(0.1))


def test_ode_step_does_not_mutate() -> None:
    state = torch.ones(2)
    Growth(dt=0.1).apply(state)
    assert objects_are_equal(state, torch.ones(2))


def test_ode_step_infer() -> None:
    assert Growth(dt=0.1).infer(Var("float", (2,))) == Var("float", (2,))


#########################
#     Tests for ODE     #
#########################


def test_ode_sample() -> None:
    values = ODE(Neg(), [1.0], dt=0.5).sample(1, sizes={"time": 2})
    # exp(-0.5) and exp(-1)
    assert objects_are_allclose(values, torch.tensor([[[0.6065307], [0.3678794]]]), atol=1e-3)


def test_ode_warmup() -> None:
    values = ODE(Neg(), [1.0], dt=0.5, warmup=1).sample(1, sizes={"time": 1})
    assert values.item() == pytest.approx(0.3678794, abs=1e-3)


def test_ode_incorrect_derivative() -> None:
    with pytest.raises(TypeError, match=r"derivative"):
        ODE(abs, [1.0])


def test_ode_incorrect_dt() -> None:
    with pytest.raises(ValueError, match=r"dt"):
        ODE(Neg(), [1.0], dt=0.0)


#############################
#     Tests for _OpStep     #
#############################


def test_op_step_derivative() -> None:
    assert _OpStep(Neg(), dt=0.1).derivative(torch.ones(2)).tolist() == [-1.0, -1.0]


def test_ode_step_forward_int() -> None:
    assert objects_are_equal(
        Growth(dt=0.1).apply(torch.tensor([1, 2])), Growth(dt=0.1).apply(torch.tensor([1.0, 2.0]))
    )
