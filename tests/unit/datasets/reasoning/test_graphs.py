from __future__ import annotations

import pytest
import torch

from startorch.datasets.reasoning import graph_connectivity, shortest_path, topological_order
from startorch.datasets.reasoning.graphs import (
    _one_hot,
    _reached,
    _source_problem,
    _validate_graph,
    node_distances,
    random_edges,
    topological_ranks,
)

##################################
#     Tests for random_edges     #
##################################


def test_random_edges_undirected() -> None:
    uniform = torch.rand(4, 6, 6, generator=torch.Generator().manual_seed(0))
    edges = random_edges.apply(uniform, prob=0.5)
    assert torch.equal(edges, edges.mT)


def test_random_edges_directed_without_cycle() -> None:
    generator = torch.Generator().manual_seed(0)
    edges = random_edges.apply(
        torch.zeros(1, 5, 5), torch.rand(1, 5, generator=generator), prob=0.5
    )
    assert torch.linalg.matrix_power(edges.float(), 5).sum().item() == 0.0


####################################
#     Tests for node_distances     #
####################################


def test_node_distances_path() -> None:
    adjacency = torch.diag_embed(torch.ones(3), offset=1).bool().unsqueeze(0)
    assert node_distances.apply(adjacency, torch.tensor([1])).tolist() == [[-1, 0, 1, 2]]


#######################################
#     Tests for topological_ranks     #
#######################################


def test_topological_ranks_without_edges() -> None:
    assert topological_ranks.apply(torch.zeros(1, 3, 3).bool()).tolist() == [[0, 1, 2]]


########################################
#     Tests for graph_connectivity     #
########################################


def test_graph_connectivity_neighbors_are_reached() -> None:
    batch = graph_connectivity().sample(16, rng=1)
    reached = batch["target"].bool()
    assert torch.equal(
        (batch["adjacency"] & reached.unsqueeze(2)).any(dim=1) & ~reached, ~reached & reached
    )


def test_graph_connectivity_source_is_reached() -> None:
    batch = graph_connectivity().sample(16, rng=1)
    assert torch.all(batch["target"][batch["source"]] == 1)


###################################
#     Tests for shortest_path     #
###################################


def test_shortest_path_neighbors_differ_by_at_most_one() -> None:
    batch = shortest_path().sample(16, rng=1)
    distance = batch["target"]
    both = batch["adjacency"] & (distance.unsqueeze(1) >= 0) & (distance.unsqueeze(2) >= 0)
    assert torch.all((distance.unsqueeze(1) - distance.unsqueeze(2))[both].abs() <= 1)


#######################################
#     Tests for topological_order     #
#######################################


def test_topological_order_edges_go_forward() -> None:
    batch = topological_order().sample(16, rng=1)
    ranks = batch["target"]
    assert torch.all((ranks.unsqueeze(2) < ranks.unsqueeze(1))[batch["adjacency"]])


@pytest.mark.parametrize("recipe", [graph_connectivity, shortest_path, topological_order])
def test_graph_tasks_without_nodes(recipe: object) -> None:
    with pytest.raises(ValueError, match=r"num_nodes"):
        recipe(num_nodes=1)


#####################################
#     Tests for _validate_graph     #
#####################################


def test_validate_graph_incorrect_prob() -> None:
    with pytest.raises(ValueError, match=r"edge_prob"):
        _validate_graph(3, 2.0)


#####################################
#     Tests for _source_problem     #
#####################################


def test_source_problem() -> None:
    assert list(_source_problem(3, 0.5)) == ["uniform", "start", "adjacency", "source", "distance"]


##############################
#     Tests for _one_hot     #
##############################


def test_one_hot() -> None:
    assert _one_hot.apply(torch.tensor([1]), num_nodes=3).tolist() == [[False, True, False]]


##############################
#     Tests for _reached     #
##############################


def test_reached() -> None:
    assert _reached.apply(torch.tensor([[0, -1, 2]])).tolist() == [[1, 0, 1]]
