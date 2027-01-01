from __future__ import annotations

import torch
from coola.equality import objects_are_equal

from startorch.core import Var
from startorch.datasets.graphs.ops import (
    AttachmentEdges,
    BlockEdges,
    NodeMask,
    PadNodes,
    _symmetrize,
)

#################################
#     Tests for _symmetrize     #
#################################


def test_symmetrize() -> None:
    edges = torch.tensor([[[True, True], [False, True]]])
    assert objects_are_equal(_symmetrize(edges), torch.tensor([[[False, True], [True, False]]]))


################################
#     Tests for BlockEdges     #
################################


def test_block_edges_without_communities() -> None:
    uniform = torch.tensor([[[0.0, 0.2], [0.9, 0.0]]])
    assert objects_are_equal(
        BlockEdges(p_in=0.5, p_out=0.0).apply(uniform),
        torch.tensor([[[False, True], [True, False]]]),
    )


def test_block_edges_with_communities() -> None:
    edges = BlockEdges(p_in=1.0, p_out=0.0).apply(
        torch.full((1, 3, 3), 0.5), torch.tensor([[0, 0, 1]])
    )
    assert objects_are_equal(
        edges,
        torch.tensor([[[False, True, False], [True, False, False], [False, False, False]]]),
    )


def test_block_edges_infer() -> None:
    assert BlockEdges(p_in=0.5, p_out=0.5).infer_var(Var("float", (3, 3))) == Var("bool", (3, 3))


#####################################
#     Tests for AttachmentEdges     #
#####################################


def test_attachment_edges_star() -> None:
    assert objects_are_equal(
        AttachmentEdges(num_edges=2).apply(torch.zeros(1, 3, 3)),
        torch.tensor([[[False, True, True], [True, False, False], [True, False, False]]]),
    )


def test_attachment_edges_earlier_nodes_of_each_new_node() -> None:
    uniform = torch.rand(4, 8, 8, generator=torch.Generator().manual_seed(1))
    edges = AttachmentEdges(num_edges=3).apply(uniform)
    assert objects_are_equal(edges.tril(-1).sum(dim=2)[:, 4:], torch.full((4, 4), 3))


def test_attachment_edges_infer() -> None:
    assert AttachmentEdges(num_edges=1).infer_var(Var("float", (3, 3))) == Var("bool", (3, 3))


##############################
#     Tests for NodeMask     #
##############################


def test_node_mask_apply() -> None:
    assert objects_are_equal(
        NodeMask(num_nodes=2).apply(torch.tensor([1, 2])),
        torch.tensor([[True, False], [True, True]]),
    )


def test_node_mask_infer() -> None:
    assert NodeMask(num_nodes=2).infer_var(Var("int")) == Var("bool", (2,))


##############################
#     Tests for PadNodes     #
##############################


def test_pad_nodes_features() -> None:
    assert objects_are_equal(
        PadNodes().apply(torch.ones(1, 2, 2), torch.tensor([[True, False]])),
        torch.tensor([[[1.0, 1.0], [0.0, 0.0]]]),
    )


def test_pad_nodes_edges() -> None:
    assert objects_are_equal(
        PadNodes(edges=True).apply(torch.ones(1, 2, 2), torch.tensor([[True, False]])),
        torch.tensor([[[1.0, 0.0], [0.0, 0.0]]]),
    )


def test_pad_nodes_infer() -> None:
    assert PadNodes().infer_var(Var("float", (2,)), Var("bool", (2,))) == Var("float", (2,))
