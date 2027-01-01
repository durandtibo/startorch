from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Op, Var
from startorch.datasets.graphs.ops import (
    AttachmentEdges,
    BlockEdges,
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


@pytest.mark.parametrize("op", [BlockEdges(p_in=0.5, p_out=0.5), AttachmentEdges(num_edges=1)])
def test_edges_axis(op: Op) -> None:
    assert op.axis == ("node", "node")


def test_attachment_edges_no_node() -> None:
    assert AttachmentEdges(num_edges=1).apply(torch.zeros(2, 0, 0)).shape == (2, 0, 0)
