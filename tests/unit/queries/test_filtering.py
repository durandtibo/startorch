from __future__ import annotations

import torch

from startorch import Model
from startorch.core.density import Estimate
from startorch.laws import Normal
from startorch.processes import Markov, Scan, prev
from startorch.queries.filtering import filter_values

###################################
#     Tests for filter_values     #
###################################


def test_filter_values_chain() -> None:
    model = Model({"s": Markov([[0.5, 0.5], [0.5, 0.5]]), "x": "s"})
    assert filter_values(model, "s", {"x": torch.tensor([[1]])}).shape == (1, 1, 2)


def test_filter_values_recurrence() -> None:
    walk = Scan(init={"x": 0.0}, step={"x": prev("x") + Normal()}, output="x")
    model = Model({"s": walk, "y": Normal(mean="s")})
    assert isinstance(
        filter_values(model, "s", {"y": torch.zeros(1, 2)}, num_particles=4, rng=1), Estimate
    )
