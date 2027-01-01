from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.datasets.graphs import (
    ErdosRenyi,
    PreferentialAttachment,
    StochasticBlockModel,
)
from startorch.datasets.graphs.models import _check_feature_size

#########################################
#     Tests for _check_feature_size     #
#########################################


def test_check_feature_size_valid() -> None:
    assert _check_feature_size(1) is None


def test_check_feature_size_incorrect() -> None:
    with pytest.raises(ValueError, match=r"feature_size"):
        _check_feature_size(0)


################################
#     Tests for ErdosRenyi     #
################################


def test_erdos_renyi_keys() -> None:
    assert list(ErdosRenyi().sample(2, sizes={"node": 4}, rng=1)) == ["adjacency", "feature"]


def test_erdos_renyi_symmetric() -> None:
    adjacency = ErdosRenyi(edge_prob=0.4).sample(3, sizes={"node": 32}, rng=1)["adjacency"]
    assert objects_are_equal(adjacency, adjacency.transpose(1, 2))


def test_erdos_renyi_edge_frequency() -> None:
    adjacency = ErdosRenyi(edge_prob=0.3).sample(100, sizes={"node": 20}, rng=1)["adjacency"]
    # 190 pairs of nodes in each graph
    assert adjacency.sum().item() / 2 / 19000 == pytest.approx(0.3, abs=0.02)


def test_erdos_renyi_min_nodes_mask() -> None:
    mask = ErdosRenyi().sample(200, sizes={"node": (2, 6)}, rng=1)["node_mask"]
    assert mask.sum(dim=1).unique().tolist() == [2, 3, 4, 5, 6]


def test_erdos_renyi_padded_nodes_have_no_edge() -> None:
    batch = ErdosRenyi(edge_prob=1.0).sample(20, sizes={"node": (2, 6)}, rng=1)
    sizes = batch["node_mask"].sum(dim=1)
    assert objects_are_equal(batch["adjacency"].sum(dim=(1, 2)), sizes * (sizes - 1))


def test_erdos_renyi_padded_features_are_zeros() -> None:
    batch = ErdosRenyi().sample(20, sizes={"node": (2, 6)}, rng=1)
    assert not batch["feature"][~batch["node_mask"]].any()


def test_erdos_renyi_incorrect_edge_prob() -> None:
    with pytest.raises(ValueError, match=r"edge_prob"):
        ErdosRenyi(edge_prob=1.5)


##########################################
#     Tests for StochasticBlockModel     #
##########################################


def test_stochastic_block_model_edges_inside_communities() -> None:
    batch = StochasticBlockModel(p_in=1.0, p_out=0.0, seed=1).sample(5, sizes={"node": 8}, rng=1)
    same = batch["target"].unsqueeze(2) == batch["target"].unsqueeze(1)
    assert objects_are_equal(batch["adjacency"], same & ~torch.eye(8, dtype=torch.bool))


def test_stochastic_block_model_features_of_a_community() -> None:
    batch = StochasticBlockModel(num_communities=2, class_sep=5.0, seed=1).sample(
        200, sizes={"node": 32}, rng=1
    )
    means = batch["feature"][batch["target"] == 0].std(dim=0)
    assert torch.all((means - 1.0).abs() < 0.1)


def test_stochastic_block_model_padded_target() -> None:
    batch = StochasticBlockModel(seed=1).sample(20, sizes={"node": (2, 6)}, rng=1)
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
    adjacency = PreferentialAttachment(num_edges=3).sample(4, sizes={"node": 10}, rng=1)[
        "adjacency"
    ]
    # 3 edges for each of the 7 nodes added to the star, which has 3 edges
    assert objects_are_equal(adjacency.sum(dim=(1, 2)) // 2, torch.full((4,), 21))


def test_preferential_attachment_old_nodes_have_more_edges() -> None:
    degree = (
        PreferentialAttachment(num_edges=1)
        .sample(500, sizes={"node": 20}, rng=1)["adjacency"]
        .sum(dim=2)
        .float()
        .mean(dim=0)
    )
    assert degree[0].item() > 3 * degree[-1].item()


@pytest.mark.parametrize("num_nodes", [0, 1, 3])
def test_preferential_attachment_small_graph_is_a_part_of_the_star(num_nodes: int) -> None:
    batch = PreferentialAttachment(num_edges=3).sample(2, sizes={"node": num_nodes}, rng=1)
    assert batch["adjacency"].sum().item() == 4 * max(num_nodes - 1, 0)


def test_preferential_attachment_incorrect_num_edges() -> None:
    with pytest.raises(ValueError, match=r"num_edges"):
        PreferentialAttachment(num_edges=0)


def test_graph_longer_node_axis_keeps_the_start() -> None:
    model = ErdosRenyi(edge_prob=0.5)
    short = model.sample(2, sizes={"node": 4}, rng=1)["adjacency"]
    longer = model.sample(2, sizes={"node": 7}, rng=1)["adjacency"]
    assert torch.equal(longer[:, :4, :4], short)
