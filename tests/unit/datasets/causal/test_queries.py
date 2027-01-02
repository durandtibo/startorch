from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.datasets.causal import causal_queries
from startorch.datasets.causal.queries import _entry, _random_graph, solve_mechanisms

######################################
#     Tests for solve_mechanisms     #
######################################


def test_solve_mechanisms_edge_against_the_order() -> None:
    weights = torch.tensor([[[0.0, 0.0], [2.0, 0.0]]])
    values = solve_mechanisms.apply(torch.ones(1, 2), weights, torch.tensor([-1]), torch.zeros(1))
    assert values.tolist() == [[3.0, 1.0]]


def test_solve_mechanisms_intervention_removes_the_parents() -> None:
    weights = torch.tensor([[[0.0, 2.0], [0.0, 0.0]]])
    values = solve_mechanisms.apply(
        torch.ones(1, 2), weights, torch.tensor([1]), torch.tensor([7.0])
    )
    assert values.tolist() == [[1.0, 7.0]]


###################################
#     Tests for _random_graph     #
###################################


def test_random_graph() -> None:
    weights = _random_graph.apply(
        torch.ones(1, 2, 2), torch.full((1, 2, 2), -1.0), torch.tensor([[0.9, 0.1]]), torch.zeros(1)
    )
    assert weights.tolist() == [[[0.0, 0.0], [-1.5, 0.0]]]


############################
#     Tests for _entry     #
############################


def test_entry() -> None:
    values = _entry.apply(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), torch.tensor([1, 0]))
    assert values.tolist() == [2.0, 3.0]


####################################
#     Tests for causal_queries     #
####################################


def test_causal_queries_outcome_is_not_the_treatment() -> None:
    batch = causal_queries(num_nodes=3).sample(64, rng=1)
    assert torch.all(batch["outcome"] != batch["treatment"])


def test_causal_queries_without_noise() -> None:
    batch = causal_queries(noise_std=0.0).sample(16, rng=1)
    assert objects_are_allclose(batch["counterfactual"], batch["interventional_mean"])


def test_causal_queries_counterfactual_of_the_observed_value() -> None:
    model = causal_queries()
    batch = model.sample(16, rng=1, keep="all")
    observed = _entry.apply(batch["observation"], batch["treatment"])
    again = solve_mechanisms.apply(batch["noise"], batch["weights"], batch["treatment"], observed)
    assert objects_are_allclose(again, batch["observation"], atol=1e-5)


def test_causal_queries_same_graph_for_the_examples() -> None:
    graph = causal_queries().sample(4, rng=1)["adjacency"]
    assert objects_are_equal(graph, graph[:1].expand_as(graph).clone())


@pytest.mark.parametrize("name", ["num_nodes", "edge_prob", "noise_std"])
def test_causal_queries_incorrect(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        causal_queries(**{name: -1})
