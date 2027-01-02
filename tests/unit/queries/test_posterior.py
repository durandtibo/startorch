from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch import Model, laws, shared
from startorch.laws import Bernoulli, Normal, Uniform
from startorch.processes import Markov
from startorch.queries.posterior import _find_ancestors, posterior

###############################
#     Tests for posterior     #
###############################


def test_posterior() -> None:
    model = Model({"y": laws.Categorical(torch.ones(2)), "x": "y"})
    out = posterior(model, "y", {"x": torch.tensor([1])})
    assert objects_are_equal(out, torch.tensor([[0.0, 1.0]]))


def test_posterior_impossible_values() -> None:
    model = Model({"y": laws.Categorical(torch.ones(2)), "x": "y"})
    with pytest.raises(ValueError, match=r"impossible for every category"):
        posterior(model, "y", {"x": torch.tensor([2])})


#####################################
#     Tests for _find_ancestors     #
#####################################


def test_find_ancestors() -> None:
    graph = Model({"x": laws.Normal(), "y": laws.Normal(mean="x"), "z": laws.Normal()}).graph
    ancestors = _find_ancestors(graph, ["y"])
    assert (graph.current["x"] in ancestors, graph.current["z"] in ancestors) == (True, False)


def test_posterior_of_tasks() -> None:
    model = Model({"p": shared(Uniform()), "y": Bernoulli("p"), "x": Normal(mean="y")})
    batch = model.sample(3, tasks=2, rng=1)
    assert posterior(model, "y", {"p": batch["p"], "x": batch["x"]}).shape == (2, 3, 2)


def test_posterior_shared_target() -> None:
    model = Model({"w": shared(Bernoulli()), "y": Normal(mean="w")})
    with pytest.raises(ValueError, match=r"target cannot be shared"):
        posterior(model, "w", {"y": torch.zeros(2)})


def test_posterior_states_of_a_chain() -> None:
    model = Model({"s": Markov([[0.9, 0.1], [0.1, 0.9]]), "x": "s"})
    result = posterior(model, "s", {"x": torch.tensor([[1, 0]])})
    assert objects_are_equal(result, torch.tensor([[[0.0, 1.0], [1.0, 0.0]]]))
