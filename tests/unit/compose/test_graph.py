from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator
from typing_extensions import override

from startorch.compose import Graph, Node, Vanilla
from startorch.compose.graph import (
    _add_specs,
    _find_producers,
    _keep_padding,
    _read_parents,
    _resolve_node,
    _sort_nodes,
)
from startorch.core import Field, Full, Op, Stream
from startorch.op import Add, Affine, Cast, Neg, Sub
from startorch.tensor import Normal, Shaped, Uniform


class Total(Op):
    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return inputs[0].sum(dim=-1, keepdim=True)


class Round(Op):
    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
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
    assert objects_are_equal(node.compute(values)[0], torch.tensor([[2, 2, 1], [2, 2, 1]]))


def test_node_compute_adds_noise() -> None:
    node = Node(["a"], Total(), noise=10.0)
    assert objects_are_equal(node.compute({"a": torch.ones(2, 3)})[0], torch.full((2, 1), 13.0))


def test_node_compute_noise_on_integers() -> None:
    node = Node(["a"], Round(), noise=1.0)
    with pytest.raises(TypeError, match=r"Noise cannot be added"):
        node.compute({"a": torch.ones(2, 1)})


def test_node_infer_concatenates_the_parents() -> None:
    node = Node(["a", "b"], Affine(3, 2, seed=1))
    assert node.infer(Field("float", (1,)), Field("float", (2,))) == (Field("float", (2,)),)


def test_node_infer_gives_each_parent_to_an_op_with_several_inputs() -> None:
    assert Node(["a", "b"], Add()).infer(Field("int"), Field("int")) == (Field("int"),)


def test_node_infer_noise_on_integers() -> None:
    with pytest.raises(TypeError, match=r"Noise cannot be added to an output of kind 'int'"):
        Node(["a"], Neg(), noise=1.0).infer(Field("int"))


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
    assert objects_are_equal(node.compute(values)[0], torch.full((2, 1), 2.0))


def test_node_compute_any_number_of_inputs() -> None:
    node = Node(["a", "a", "a"], Add())
    assert objects_are_equal(node.compute({"a": torch.ones(2, 1)})[0], torch.full((2, 1), 3.0))


def test_node_incorrect_number_of_parents() -> None:
    with pytest.raises(ValueError, match=r"Sub takes 2 input"):
        Node(["a"], Sub())


###########################
#     Tests for Graph     #
###########################


def test_graph_generate_roots() -> None:
    batch = Graph({"a": 1.0, "b": 2}).generate((2,))
    assert objects_are_equal(batch, {"a": torch.ones(2), "b": torch.full((2,), 2)})


def test_graph_generate_shaped_roots() -> None:
    batch = Graph({"a": Shaped(1.0, 3), "b": 1.0}).generate((2, 4))
    assert {key: tuple(value.shape) for key, value in batch.items()} == {
        "a": (2, 4, 3),
        "b": (2, 4),
    }


def test_graph_keys_keep_the_order_of_the_roots() -> None:
    assert Graph({"b": 1.0, "a": 2.0}).keys == ("b", "a")


@pytest.mark.parametrize("seed", [1, 2])
def test_graph_generate_same_random_seed(seed: int) -> None:
    generator = Graph({"a": Uniform()})
    assert objects_are_equal(
        generator.generate((4,), rng=make_torch_generator(seed)),
        generator.generate((4,), rng=make_torch_generator(seed)),
    )


def make_graph() -> Graph:
    return Graph(
        {
            "y": Node(["x", "z"], Total()),
            "x": Node(["z"], Total(), noise=Normal(std=0.1)),
            "z": Shaped(Uniform(), 3),
        }
    )


def test_graph_repr() -> None:
    assert str(make_graph()).startswith("Graph(")


@pytest.mark.parametrize("size", [(4,), (2, 5), (0,)])
def test_graph_generate_shape(size: tuple[int, ...]) -> None:
    batch = make_graph().generate(size)
    assert {key: value.shape for key, value in batch.items()} == {
        "z": (*size, 3),
        "x": (*size, 1),
        "y": (*size, 1),
    }


def test_graph_generate_values() -> None:
    generator = Graph({"z": Full(1.0), "a": Shaped(Full(2.0), 2), "y": Node(["a"], Total())})
    batch = generator.generate((2,))
    assert objects_are_equal(
        batch,
        {"a": torch.full((2, 2), 2.0), "y": torch.full((2, 1), 4.0), "z": torch.ones(2)},
    )


def test_graph_generate_order_of_the_mapping_does_not_matter() -> None:
    nodes = {"b": Uniform(), "a": Uniform()}
    assert objects_are_equal(
        Graph(nodes).generate((4,), rng=make_torch_generator(1)),
        Graph(dict(reversed(nodes.items()))).generate((4,), rng=make_torch_generator(1)),
    )


def test_graph_generate_keys_in_topological_order() -> None:
    assert list(make_graph().generate((2,))) == ["z", "x", "y"]


def test_graph_configuration() -> None:
    generator = Graph(
        {
            "z": {"_target_": "startorch.tensor.Shaped", "generator": 1.0, "feature_size": 3},
            "y": {
                "_target_": "startorch.compose.Node",
                "parents": ["z"],
                "op": {
                    "_target_": "startorch.op.Affine",
                    "seed": 1,
                    "in_size": 3,
                    "out_size": 2,
                },
            },
        }
    )
    assert generator.generate((4,))["y"].shape == (4, 2)


def test_graph_intervention_replaces_one_node() -> None:
    nodes = {"z": Shaped(Uniform(), 2), "y": Node(["z"], Affine(2, 1, seed=1))}
    batch = Graph({**nodes, "z": Shaped(Full(0.0), 2)}).generate((3,))
    assert objects_are_equal(batch["z"], torch.zeros(3, 2))


def test_graph_generate_incorrect_parent_shape() -> None:
    generator = Graph({"z": Shaped(Uniform(), (2, 2)), "y": Node(["z"], Total())})
    with pytest.raises(ValueError, match=r"parent 'z' of 'y' has to have the shape"):
        generator.generate((4,))


def test_graph_empty() -> None:
    with pytest.raises(ValueError, match=r"`nodes` or `sources`"):
        Graph({})


def test_graph_not_a_mapping() -> None:
    with pytest.raises(TypeError, match=r"nodes"):
        Graph([Uniform()])


def test_graph_unknown_parent() -> None:
    with pytest.raises(ValueError, match=r"parent 'z' of 'y' is not a key"):
        Graph({"y": Node(["z"], Total())})


def test_graph_cycle() -> None:
    with pytest.raises(ValueError, match=r"cycle"):
        Graph({"a": Node(["b"], Total()), "b": Node(["a"], Total())})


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
        _resolve_node({"_target_": "startorch.op.Affine", "seed": 1, "in_size": 1, "out_size": 1})


def test_resolve_node_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"Generator"):
        _resolve_node("abc")


#################################
#     Tests for _sort_nodes     #
#################################


def test_sort_nodes_ties_by_position() -> None:
    nodes = {"c": Uniform(), "a": Node(["c"], Total()), "b": Uniform()}
    assert _sort_nodes(nodes, _find_producers(nodes, ())) == ["c", "a", "b"]


def test_sort_nodes_diamond() -> None:
    nodes = {
        "d": Node(["b", "c"], Total()),
        "c": Node(["a"], Total()),
        "b": Node(["a"], Total()),
        "a": Uniform(),
    }
    assert _sort_nodes(nodes, _find_producers(nodes, ())) == ["a", "c", "b", "d"]


def test_sort_nodes_repeated_parent() -> None:
    assert _sort_nodes({"a": Uniform(), "b": Node(["a", "a"], Total())}, {"a": "a", "b": "b"}) == [
        "a",
        "b",
    ]


def test_sort_nodes_self_loop() -> None:
    with pytest.raises(ValueError, match=r"cycle"):
        _sort_nodes({"a": Node(["a"], Total())}, {"a": "a"})


#############################################
#     Tests for sources and overwriting     #
#############################################


class Split(Op):
    r"""An operation with two outputs: the doubled value and a flag."""

    num_outputs = 2

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> tuple[torch.Tensor, ...]:
        return inputs[0] * 2, inputs[0] > 0

    @override
    def _infer(self, *fields: Field) -> tuple[Field, ...]:
        return fields[0], replace(fields[0], kind="bool")


def padded() -> Vanilla:
    return Vanilla(
        {
            "x": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
            "mask": torch.tensor([[True, False], [True, True]]),
        }
    )


def test_graph_sources_keys() -> None:
    generator = Graph(sources=[Vanilla({"b": [1]}), Vanilla({"a": [2]})])
    assert objects_are_equal(
        generator.generate((1,)), {"b": torch.tensor([1]), "a": torch.tensor([2])}
    )


def test_graph_sources_have_their_own_streams() -> None:
    generator = Graph(sources=[Graph({"a": Uniform()}), Graph({"b": Uniform()})])
    batch = generator.generate((4,), rng=1)
    assert not torch.equal(batch["a"], batch["b"])


def test_graph_sources_duplicated_key() -> None:
    with pytest.raises(KeyError, match=r"Duplicated keys"):
        Graph(sources=[Vanilla({"a": [1]}), Vanilla({"a": [2]})])


def test_graph_source_of_tensors() -> None:
    with pytest.raises(TypeError, match=r"Expected a generator of batches"):
        Graph(sources=[Uniform()])


def test_graph_sources_not_a_sequence() -> None:
    with pytest.raises(TypeError, match=r"sources"):
        Graph(sources=Vanilla({"a": [1]}))


def test_graph_no_node_and_no_source() -> None:
    with pytest.raises(ValueError, match=r"`nodes` or `sources`"):
        Graph()


def test_graph_outputs_order() -> None:
    generator = Graph({"a": 1.0, "b": 2.0, "c": 3.0}, outputs=["c", "a"])
    assert list(generator.generate((1,))) == ["c", "a"]


def test_graph_outputs_keys() -> None:
    assert Graph({"a": 1.0, "b": 2.0}, outputs=["b"]).keys == ("b",)


@pytest.mark.parametrize(
    ("outputs", "match"), [(["z"], r"Unknown outputs"), (["a", "a"], r"have to be different")]
)
def test_graph_incorrect_outputs(outputs: list[str], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Graph({"a": 1.0}, outputs=outputs)


def test_graph_outputs_not_a_sequence() -> None:
    with pytest.raises(TypeError, match=r"outputs"):
        Graph({"a": 1.0}, outputs="a")


def test_graph_new_key_from_scalar_source_key() -> None:
    generator = Graph({"y": Node(["x"], Neg())}, sources=[Vanilla({"x": [1.0, 2.0]})])
    assert objects_are_equal(generator.generate((2,))["y"], torch.tensor([[-1.0], [-2.0]]))


def test_graph_overwrite_without_mask() -> None:
    generator = Graph({"x": Node(["x"], Neg())}, sources=[Vanilla({"x": [1.0, 2.0]})])
    assert objects_are_equal(generator.generate((2,)), {"x": torch.tensor([-1.0, -2.0])})


def test_graph_overwrite_is_read_by_the_other_nodes() -> None:
    generator = Graph(
        {"y": Node(["x"], Neg()), "x": Node(["x"], Neg())}, sources=[Vanilla({"x": [1.0]})]
    )
    assert objects_are_equal(generator.generate((1,))["y"], torch.tensor([[1.0]]))


def test_graph_overwrite_keeps_the_padding() -> None:
    generator = Graph({"x": Node(["x"], Neg())}, sources=[padded()])
    assert objects_are_equal(
        generator.generate((2, 2))["x"], torch.tensor([[-1.0, 2.0], [-3.0, -4.0]])
    )


def test_graph_overwrite_extra_flags_are_false_on_padding() -> None:
    generator = Graph({"x": Node(["x"], Split(), extra=["flag"])}, sources=[padded()])
    assert objects_are_equal(
        generator.generate((2, 2))["flag"], torch.tensor([[True, False], [True, True]])
    )


def test_graph_overwrite_noise_keeps_the_padding() -> None:
    generator = Graph({"x": Node(["x"], Add(), noise=10.0)}, sources=[padded()])
    assert objects_are_equal(
        generator.generate((2, 2))["x"], torch.tensor([[11.0, 2.0], [13.0, 14.0]])
    )


def test_graph_overwrite_adding_a_node_does_not_change_the_source() -> None:
    source = Graph({"a": Uniform()})
    first = Graph(sources=[source]).generate((3,), rng=1)
    second = Graph({"b": Node(["a"], Neg())}, sources=[source]).generate((3,), rng=1)
    assert objects_are_equal(first["a"], second["a"])


def test_graph_overwrite_changes_the_data_type_of_padded_data() -> None:
    generator = Graph({"x": Node(["x"], Cast(torch.long))}, sources=[padded()])
    with pytest.raises(TypeError, match=r"cannot change its data type"):
        generator.generate((2, 2))


def test_graph_overwrite_without_reading_the_key() -> None:
    with pytest.raises(KeyError, match=r"A node that overwrites it has to have it as parent"):
        Graph({"x": 1.0}, sources=[padded()])


def test_graph_overwrite_the_mask() -> None:
    with pytest.raises(ValueError, match=r"The padding mask 'mask' cannot be overwritten"):
        Graph({"mask": Node(["mask"], Neg())}, sources=[padded()])


@pytest.mark.parametrize("extra", ["x", "y"])
def test_graph_duplicated_extra_key(extra: str) -> None:
    nodes = {"y": Node(["x"], Split(), extra=[extra])}
    with pytest.raises(KeyError, match=r"Duplicated keys"):
        Graph(nodes, sources=[padded()])


def test_graph_extra_key_as_parent() -> None:
    generator = Graph(
        {"b": Node(["flag"], Cast(torch.long)), "a": Node(["x"], Split(), extra=["flag"])},
        sources=[Vanilla({"x": [1.0]})],
    )
    assert list(generator.generate((1,))) == ["x", "a", "flag", "b"]


def test_node_extra() -> None:
    assert Node(["a"], Split(), extra=["b"]).extra == ("b",)


def test_node_incorrect_number_of_extra() -> None:
    with pytest.raises(ValueError, match=r"Split has 2 output"):
        Node(["a"], Split())


def test_node_repeated_extra() -> None:
    with pytest.raises(ValueError, match=r"have to be different"):
        Node(["a"], Split(), extra=["b", "b"])


@pytest.mark.parametrize("extra", ["b", [1]])
def test_node_incorrect_extra(extra: object) -> None:
    with pytest.raises(TypeError, match=r"extra"):
        Node(["a"], Split(), extra=extra)


def test_find_producers() -> None:
    nodes = {"a": Node(["x"], Split(), extra=["b"])}
    assert _find_producers(nodes, ("x",)) == {"a": "a", "b": "a"}


def test_add_specs_unknown_parent() -> None:
    with pytest.raises(ValueError, match=r"is not a key of the graph"):
        _add_specs({}, "a", Node(["b"], Neg()), overwrite=False)


def test_add_specs_new_key_of_a_scalar() -> None:
    specs = {"x": Field("float", ())}
    _add_specs(specs, "y", Node(["x"], Neg()), overwrite=False)
    assert specs["y"] == Field("float", (1,))


def test_read_parents_overwrite_different_number_of_dimensions() -> None:
    data = {"x": torch.ones(2), "y": torch.ones(2, 1)}
    with pytest.raises(ValueError, match=r"same number of dimensions"):
        _read_parents(data, "x", Node(["x", "y"], Add()), (2,), overwrite=True)


def test_keep_padding_changes_the_shape() -> None:
    mask = torch.ones(2, 3, dtype=torch.bool)
    with pytest.raises(ValueError, match=r"cannot change its shape"):
        _keep_padding(mask, torch.ones(2, 3), (torch.ones(2, 3, 1),), "x")


def test_keep_padding_value_without_time() -> None:
    mask = torch.ones(2, 3, dtype=torch.bool)
    outputs = (torch.zeros(2),)
    assert _keep_padding(mask, torch.ones(2), outputs, "x") is outputs


def test_sort_nodes_overwrite_reads_the_source() -> None:
    nodes = {"x": Node(["x"], Neg())}
    assert _sort_nodes(nodes, {"x": "x"}, ("x",)) == ["x"]
