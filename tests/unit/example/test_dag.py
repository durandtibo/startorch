from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator
from typing_extensions import override

from startorch.core import Full, Op
from startorch.example import DAG, Node
from startorch.example.dag import _resolve_node, _sort_nodes
from startorch.op import Add, Affine, Sub
from startorch.tensor import Normal, Shaped, Uniform


class Total(Op):
    @override
    def _apply(self, *inputs: torch.Tensor, rng: torch.Generator | None) -> torch.Tensor:
        return inputs[0].sum(dim=-1, keepdim=True)


class Round(Op):
    @override
    def _apply(self, *inputs: torch.Tensor, rng: torch.Generator | None) -> torch.Tensor:
        return inputs[0].long()


##########################
#     Tests for Node     #
##########################


def test_node_repr() -> None:
    assert str(Node(["a"], Total())).startswith("Node(")


def test_node_parents() -> None:
    assert Node(["a", "b"], Total()).parents == ("a", "b")


def test_node_compute_concatenates_in_order() -> None:
    node = Node(["b", "a"], Round())
    values = {"a": torch.full((2, 1), 1.0), "b": torch.full((2, 2), 2.0)}
    assert objects_are_equal(node.compute(values), torch.tensor([[2, 2, 1], [2, 2, 1]]))


def test_node_compute_adds_noise() -> None:
    node = Node(["a"], Total(), noise=10.0)
    assert objects_are_equal(node.compute({"a": torch.ones(2, 3)}), torch.full((2, 1), 13.0))


def test_node_compute_noise_on_integers() -> None:
    node = Node(["a"], Round(), noise=1.0)
    with pytest.raises(TypeError, match=r"Noise cannot be added"):
        node.compute({"a": torch.ones(2, 1)})


def test_node_compute_missing_parent() -> None:
    with pytest.raises(KeyError, match=r"a"):
        Node(["a"], Total()).compute({})


def test_node_incorrect_parents() -> None:
    with pytest.raises(TypeError, match=r"parents"):
        Node("ab", Total())


def test_node_no_parent() -> None:
    with pytest.raises(ValueError, match=r"parents"):
        Node([], Total())


def test_node_incorrect_parent() -> None:
    with pytest.raises(TypeError, match=r"parent"):
        Node([1], Total())


def test_node_incorrect_op() -> None:
    with pytest.raises(TypeError, match=r"Op"):
        Node(["a"], Uniform())


def test_node_compute_one_tensor_for_each_parent() -> None:
    node = Node(["b", "a"], Sub())
    values = {"a": torch.full((2, 1), 1.0), "b": torch.full((2, 1), 3.0)}
    assert objects_are_equal(node.compute(values), torch.full((2, 1), 2.0))


def test_node_compute_any_number_of_inputs() -> None:
    node = Node(["a", "a", "a"], Add())
    assert objects_are_equal(node.compute({"a": torch.ones(2, 1)}), torch.full((2, 1), 3.0))


def test_node_incorrect_number_of_parents() -> None:
    with pytest.raises(ValueError, match=r"Sub takes 2 input"):
        Node(["a"], Sub())


#########################
#     Tests for DAG     #
#########################


def make_dag() -> DAG:
    return DAG(
        {
            "y": Node(["x", "z"], Total()),
            "x": Node(["z"], Total(), noise=Normal(std=0.1)),
            "z": Shaped(Uniform(), 3),
        }
    )


def test_dag_repr() -> None:
    assert str(make_dag()).startswith("DAG(")


@pytest.mark.parametrize("size", [(4,), (2, 5), (0,)])
def test_dag_generate_shape(size: tuple[int, ...]) -> None:
    batch = make_dag().generate(size)
    assert {key: value.shape for key, value in batch.items()} == {
        "z": (*size, 3),
        "x": (*size, 1),
        "y": (*size, 1),
    }


def test_dag_generate_values() -> None:
    generator = DAG({"z": Full(1.0), "a": Shaped(Full(2.0), 2), "y": Node(["a"], Total())})
    batch = generator.generate((2,))
    assert objects_are_equal(
        batch,
        {"a": torch.full((2, 2), 2.0), "y": torch.full((2, 1), 4.0), "z": torch.ones(2)},
    )


def test_dag_generate_order_of_the_mapping_does_not_matter() -> None:
    nodes = {"b": Uniform(), "a": Uniform()}
    assert objects_are_equal(
        DAG(nodes).generate((4,), rng=make_torch_generator(1)),
        DAG(dict(reversed(nodes.items()))).generate((4,), rng=make_torch_generator(1)),
    )


def test_dag_generate_keys_in_topological_order() -> None:
    assert list(make_dag().generate((2,))) == ["z", "x", "y"]


def test_dag_configuration() -> None:
    generator = DAG(
        {
            "z": {"_target_": "startorch.tensor.Shaped", "generator": 1.0, "feature_size": 3},
            "y": {
                "_target_": "startorch.example.Node",
                "parents": ["z"],
                "op": {
                    "_target_": "startorch.op.Affine",
                    "in_size": 3,
                    "out_size": 2,
                },
            },
        }
    )
    assert generator.generate((4,))["y"].shape == (4, 2)


def test_dag_intervention_replaces_one_node() -> None:
    nodes = {"z": Shaped(Uniform(), 2), "y": Node(["z"], Affine(2, 1))}
    batch = DAG({**nodes, "z": Shaped(Full(0.0), 2)}).generate((3,))
    assert objects_are_equal(batch["z"], torch.zeros(3, 2))


@pytest.mark.parametrize("parent_size", [(), (2, 2)])
def test_dag_generate_incorrect_parent_shape(parent_size: tuple[int, ...]) -> None:
    generator = DAG({"z": Shaped(Uniform(), parent_size), "y": Node(["z"], Total())})
    with pytest.raises(ValueError, match=r"parent 'z' of 'y' has to have the shape"):
        generator.generate((4,))


def test_dag_empty() -> None:
    with pytest.raises(ValueError, match=r"nodes"):
        DAG({})


def test_dag_not_a_mapping() -> None:
    with pytest.raises(TypeError, match=r"nodes"):
        DAG([Uniform()])


def test_dag_unknown_parent() -> None:
    with pytest.raises(ValueError, match=r"parent 'z' of 'y' is not a node"):
        DAG({"y": Node(["z"], Total())})


def test_dag_cycle() -> None:
    with pytest.raises(ValueError, match=r"cycle"):
        DAG({"a": Node(["b"], Total()), "b": Node(["a"], Total())})


###################################
#     Tests for _resolve_node     #
###################################


def test_resolve_node_node() -> None:
    node = Node(["a"], Total())
    assert _resolve_node(node) is node


def test_resolve_node_number() -> None:
    assert repr(_resolve_node(1.0)) == "Full(value=1.0, dtype=None)"


def test_resolve_node_configuration() -> None:
    assert repr(_resolve_node({"_target_": "startorch.tensor.Uniform"})) == repr(Uniform())


def test_resolve_node_incorrect_configuration() -> None:
    with pytest.raises(TypeError, match=r"A node has to be"):
        _resolve_node({"_target_": "startorch.op.Affine", "in_size": 1, "out_size": 1})


def test_resolve_node_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"Generator"):
        _resolve_node("abc")


#################################
#     Tests for _sort_nodes     #
#################################


def test_sort_nodes_ties_by_name() -> None:
    nodes = {"c": Uniform(), "a": Node(["c"], Total()), "b": Uniform()}
    assert _sort_nodes(nodes) == ["b", "c", "a"]


def test_sort_nodes_diamond() -> None:
    nodes = {
        "d": Node(["b", "c"], Total()),
        "c": Node(["a"], Total()),
        "b": Node(["a"], Total()),
        "a": Uniform(),
    }
    assert _sort_nodes(nodes) == ["a", "b", "c", "d"]


def test_sort_nodes_repeated_parent() -> None:
    assert _sort_nodes({"a": Uniform(), "b": Node(["a", "a"], Total())}) == ["a", "b"]


def test_sort_nodes_self_loop() -> None:
    with pytest.raises(ValueError, match=r"cycle"):
        _sort_nodes({"a": Node(["a"], Total())})
