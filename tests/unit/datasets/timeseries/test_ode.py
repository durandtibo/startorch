from __future__ import annotations

import math

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.datasets.timeseries.ode import ODEStep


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
