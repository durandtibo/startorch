from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.datasets.graphs import (
    ErdosRenyi,
    PreferentialAttachment,
    StochasticBlockModel,
)
from startorch.datasets.graphs.models import _check_sizes

##################################
#     Tests for _check_sizes     #
##################################


def test_check_sizes_valid() -> None:
    assert _check_sizes(4, 2, 1) is None


@pytest.mark.parametrize(
    ("sizes", "name"),
    [((0, 2, None), "num_nodes"), ((4, 0, None), "feature_size"), ((4, 2, 5), "min_nodes")],
)
def test_check_sizes_incorrect(sizes: tuple, name: str) -> None:
    with pytest.raises(ValueError, match=name):
        _check_sizes(*sizes)


################################
#     Tests for ErdosRenyi     #
################################


def test_erdos_renyi_keys() -> None:
    assert list(ErdosRenyi(num_nodes=4).sample(2, rng=1)) == ["adjacency", "feature"]


def test_erdos_renyi_symmetric() -> None:
    adjacency = ErdosRenyi(edge_prob=0.4).sample(3, rng=1)["adjacency"]
    assert objects_are_equal(adjacency, adjacency.transpose(1, 2))


def test_erdos_renyi_edge_frequency() -> None:
    adjacency = ErdosRenyi(num_nodes=20, edge_prob=0.3).sample(100, rng=1)["adjacency"]
    # 190 pairs of nodes in each graph
    assert adjacency.sum().item() / 2 / 19000 == pytest.approx(0.3, abs=0.02)


def test_erdos_renyi_min_nodes_mask() -> None:
    mask = ErdosRenyi(num_nodes=6, min_nodes=2).sample(200, rng=1)["node_mask"]
    assert mask.sum(dim=1).unique().tolist() == [2, 3, 4, 5, 6]


def test_erdos_renyi_padded_nodes_have_no_edge() -> None:
    batch = ErdosRenyi(num_nodes=6, edge_prob=1.0, min_nodes=2).sample(20, rng=1)
    sizes = batch["node_mask"].sum(dim=1)
    assert objects_are_equal(batch["adjacency"].sum(dim=(1, 2)), sizes * (sizes - 1))


def test_erdos_renyi_padded_features_are_zeros() -> None:
    batch = ErdosRenyi(num_nodes=6, min_nodes=2).sample(20, rng=1)
    assert not batch["feature"][~batch["node_mask"]].any()


def test_erdos_renyi_incorrect_edge_prob() -> None:
    with pytest.raises(ValueError, match=r"edge_prob"):
        ErdosRenyi(edge_prob=1.5)


##########################################
#     Tests for StochasticBlockModel     #
##########################################


def test_stochastic_block_model_edges_inside_communities() -> None:
    batch = StochasticBlockModel(num_nodes=8, p_in=1.0, p_out=0.0, seed=1).sample(5, rng=1)
    same = batch["target"].unsqueeze(2) == batch["target"].unsqueeze(1)
    assert objects_are_equal(batch["adjacency"], same & ~torch.eye(8, dtype=torch.bool))


def test_stochastic_block_model_features_of_a_community() -> None:
    batch = StochasticBlockModel(num_communities=2, class_sep=5.0, seed=1).sample(200, rng=1)
    means = batch["feature"][batch["target"] == 0].std(dim=0)
    assert torch.all((means - 1.0).abs() < 0.1)


def test_stochastic_block_model_padded_target() -> None:
    batch = StochasticBlockModel(num_nodes=6, min_nodes=2, seed=1).sample(20, rng=1)
    assert not batch["target"][~batch["node_mask"]].any()


@pytest.mark.parametrize(
    ("name", "value"),
    [("num_communities", 0), ("p_in", -0.1), ("p_out", 2.0), ("class_sep", -1.0)],
)
def test_stochastic_block_model_incorrect_argument(name: str, value: float) -> None:
    with pytest.raises(ValueError, match=name):
        StochasticBlockModel(**{name: value}, seed=1)


############################################
#     Tests for PreferentialAttachment     #
############################################


def test_preferential_attachment_number_of_edges() -> None:
    adjacency = PreferentialAttachment(num_nodes=10, num_edges=3).sample(4, rng=1)["adjacency"]
    # 3 edges for each of the 7 nodes added to the star, which has 3 edges
    assert objects_are_equal(adjacency.sum(dim=(1, 2)) // 2, torch.full((4,), 21))


def test_preferential_attachment_old_nodes_have_more_edges() -> None:
    degree = (
        PreferentialAttachment(num_nodes=20, num_edges=1)
        .sample(500, rng=1)["adjacency"]
        .sum(dim=2)
        .float()
        .mean(dim=0)
    )
    assert degree[0].item() > 3 * degree[-1].item()


@pytest.mark.parametrize("num_edges", [0, 4])
def test_preferential_attachment_incorrect_num_edges(num_edges: int) -> None:
    with pytest.raises(ValueError, match=r"num_edges"):
        PreferentialAttachment(num_nodes=4, num_edges=num_edges)
