from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch import Model, laws, shared
from startorch.laws import Normal
from startorch.queries.condition import _read_observed, condition


def pair_model() -> Model:
    return Model({"x": laws.Normal(), "y": laws.Normal(mean="x")})


###############################
#     Tests for condition     #
###############################


def test_condition() -> None:
    particles = condition(pair_model(), {"y": 2.0}, num_particles=8, rng=1)
    assert particles.values["y"].tolist() == [2.0] * 8


def test_condition_deterministic() -> None:
    model = Model({"x": laws.Normal(), "y": "x"})
    with pytest.raises(NotImplementedError, match=r"not a law"):
        condition(model, {"y": 2.0}, num_particles=2)


####################################
#     Tests for _read_observed     #
####################################


def test_read_observed() -> None:
    graph = pair_model().graph
    context, given = _read_observed(
        graph, {"y": 2.0}, num_particles=2, sizes=None, rng=1, device=None
    )
    assert context.num_examples == 2
    assert objects_are_equal(given, {graph.current["y"]: torch.tensor([2.0, 2.0])})


def test_condition_shared_values_of_each_particle() -> None:
    model = Model({"w": shared(Normal()), "y": Normal(mean="w")})
    particles = condition(model, {"y": 1.0}, num_particles=5, rng=1)
    assert len(particles.values["w"].unique()) == 5
