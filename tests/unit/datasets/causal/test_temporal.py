from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.datasets.causal import temporal_causal_graph
from startorch.datasets.causal.temporal import _example_graph, _lag_weights, lagged_values

###################################
#     Tests for lagged_values     #
###################################


def test_lagged_values_second_lag() -> None:
    weights = torch.zeros(1, 4, 2, 1, 1)
    weights[:, :, 1] = 1.0
    noise = torch.tensor([[[1.0], [0.0], [0.0], [0.0]]])
    flags = torch.zeros(1, 4, 1).bool()
    values = lagged_values.apply(noise, weights, flags, noise)
    # tanh(1) two steps after the noise
    assert values[0, 2].item() == pytest.approx(0.7615942)


def test_lagged_values_without_steps() -> None:
    empty = torch.zeros(1, 0, 2)
    values = lagged_values.apply(empty, torch.zeros(1, 0, 1, 2, 2), empty.bool(), empty)
    assert values.shape == (1, 0, 2)


##################################
#     Tests for _lag_weights     #
##################################


def test_lag_weights() -> None:
    weights = _lag_weights.apply(torch.tensor([[1.0, 1.0, 0.0]]), torch.tensor([[0.1, -0.1, 1.0]]))
    assert weights.tolist() == [pytest.approx([0.6, -0.6, 0.0])]


####################################
#     Tests for _example_graph     #
####################################


def test_example_graph() -> None:
    graph = _example_graph.apply(torch.tensor([[1, 0]]), torch.zeros(1))
    assert graph.tolist() == [[True, False]]


def test_temporal_causal_graph_same_graph_for_the_examples() -> None:
    graph = temporal_causal_graph().sample(4, sizes={"time": 2}, rng=1)["adjacency"]
    assert objects_are_equal(graph, graph[:1].expand_as(graph).clone())


###########################################
#     Tests for temporal_causal_graph     #
###########################################


def test_temporal_causal_graph_intervened_values_are_constant() -> None:
    batch = temporal_causal_graph(intervention_prob=1.0).sample(4, sizes={"time": 5}, rng=1)
    assert objects_are_equal(batch["value"], batch["value"][:, :1].expand(4, 5, 5).clone())


def test_temporal_causal_graph_without_edges_is_noise() -> None:
    model = temporal_causal_graph(edge_prob=0.0)
    batch = model.sample(4, sizes={"time": 5}, rng=1, keep="all")
    assert objects_are_equal(batch["value"], batch["noise"])


@pytest.mark.parametrize("name", ["num_nodes", "max_lag", "edge_prob", "intervention_prob"])
def test_temporal_causal_graph_incorrect(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        temporal_causal_graph(**{name: -1})
