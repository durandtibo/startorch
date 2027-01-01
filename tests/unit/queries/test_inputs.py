from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
import torch
from coola.equality import objects_are_allclose

from startorch import Model, laws, ops, processes
from startorch.core import Ref
from startorch.core.expr import make_context
from startorch.core.plan import Plan
from startorch.queries.inputs import NodeInputs, _plan_graph, node_log_density

if TYPE_CHECKING:
    from startorch.core.expr import Context


def query_context(**sizes: int) -> Context:
    return make_context(2, sizes=sizes, rng=0, device="cpu")


def inputs_of(variables: dict[str, Any], name: str = "x") -> NodeInputs:
    graph = Model(variables).graph
    return NodeInputs(graph, name, graph.current[name], {}, query_context())


################################
#     Tests for NodeInputs     #
################################


def test_node_inputs_variables() -> None:
    assert list(inputs_of({"x": laws.Normal()}).variables) == ["mean", "std"]


def test_node_inputs_is_random() -> None:
    assert inputs_of({"x": laws.Normal(mean=laws.Normal())}).is_random("mean")


def test_node_inputs_is_not_random() -> None:
    assert not inputs_of({"x": laws.Normal(mean=2.0)}).is_random("mean")


def test_node_inputs_value() -> None:
    assert inputs_of({"x": laws.Normal(mean=2.0)}).value("mean").tolist() == [2.0, 2.0]


def test_node_inputs_log_density() -> None:
    inputs = inputs_of({"x": ops.Exp()(laws.Normal())})
    assert objects_are_allclose(
        inputs.log_density("0", torch.zeros(2)), torch.tensor([-0.9189385, -0.9189385])
    )


def test_node_inputs_check_summed_out_anonymous_node() -> None:
    inputs_of({"x": laws.Normal() * 2.0}).check_summed_out("0")


def test_node_inputs_check_summed_out_variable() -> None:
    inputs = inputs_of({"x": laws.Normal(), "y": Ref("x") * 2.0}, name="y")
    with pytest.raises(NotImplementedError, match=r"a part of it is used elsewhere"):
        inputs.check_summed_out("0")


def test_node_inputs_check_summed_out_read_twice() -> None:
    noise = laws.Normal()
    inputs = inputs_of({"x": noise * 2.0, "y": noise * 3.0})
    with pytest.raises(NotImplementedError, match=r"a part of it is used elsewhere"):
        inputs.check_summed_out("0")


######################################
#     Tests for node_log_density     #
######################################


def test_node_log_density() -> None:
    graph = Model({"x": laws.Normal()}).graph
    density = node_log_density(
        graph, "x", graph.current["x"], value=torch.zeros(2), known={}, context=query_context()
    )
    assert objects_are_allclose(density, torch.tensor([-0.9189385, -0.9189385]))


def test_node_log_density_no_closed_form() -> None:
    graph = Model({"x": processes.ColoredNoise()}).graph
    with pytest.raises(NotImplementedError, match=r"a part of it is not a law"):
        node_log_density(
            graph,
            "x",
            graph.current["x"],
            value=torch.zeros(2, 3),
            known={},
            context=query_context(time=3),
        )


def test_node_inputs_log_density_recovered() -> None:
    known: dict = {}
    graph = Model({"x": ops.Exp()(laws.Normal())}).graph
    inputs = NodeInputs(graph, "x", graph.current["x"], known, query_context())
    inputs.log_density("0", torch.zeros(2), recovered=True)
    (child,) = graph.plan.nodes[graph.current["x"]].inputs.values()
    assert known[child].tolist() == [0.0, 0.0]


def test_node_inputs_plan_value() -> None:
    graph = Model({"x": 2.0}).graph
    inputs = inputs_of({"x": laws.Normal()})
    value = inputs.plan_value(graph.plan, graph.current["x"], known={}, context=query_context())
    assert value.tolist() == [2.0, 2.0]


def test_node_inputs_plan_value_random() -> None:
    graph = Model({"x": laws.Normal()}).graph
    inputs = inputs_of({"x": laws.Normal()})
    index = graph.current["x"]
    assert inputs.plan_value(graph.plan, index, known={}, context=query_context()) is None


def test_node_inputs_plan_log_density() -> None:
    graph = Model({"x": laws.Normal()}).graph
    inputs = inputs_of({"x": laws.Normal()})
    index = graph.current["x"]
    density = inputs.plan_log_density(
        graph.plan, index, value=torch.zeros(2), known={}, context=query_context()
    )
    assert objects_are_allclose(density, torch.tensor([-0.9189385, -0.9189385]))


#################################
#     Tests for _plan_graph     #
#################################


def test_plan_graph() -> None:
    plan = Plan()
    graph = _plan_graph(plan)
    assert (graph.plan, graph.current, graph.order) == (plan, {}, [])
