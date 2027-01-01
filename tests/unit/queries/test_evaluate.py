from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from startorch import Model, laws, processes
from startorch.core import Constant, Ref
from startorch.core.expr import make_context
from startorch.queries.evaluate import compute_deterministic, evaluate, needs_draw

if TYPE_CHECKING:
    from startorch.core.expr import Context


def query_context(**sizes: int) -> Context:
    return make_context(2, sizes=sizes, rng=0, device="cpu")


def walk() -> processes.Wiener:
    return processes.ColoredNoise()


################################
#     Tests for needs_draw     #
################################


def test_needs_draw() -> None:
    graph = Model({"x": laws.Normal() + 1.0}).graph
    assert needs_draw(graph, graph.current["x"], {})


def test_needs_draw_known_input() -> None:
    graph = Model({"x": laws.Normal(), "y": Ref("x") + 1.0}).graph
    assert not needs_draw(graph, graph.current["y"], {graph.current["x"]: torch.zeros(1)})


@pytest.mark.parametrize("expr", [Constant(1.0) + 1.0, processes.Arange() + 1])
def test_needs_draw_deterministic(expr: object) -> None:
    graph = Model({"x": expr}).graph
    assert not needs_draw(graph, graph.current["x"], {})


##############################
#     Tests for evaluate     #
##############################


def test_evaluate_computes_the_inputs() -> None:
    graph = Model({"x": 2.0, "y": Ref("x") * 3.0}).graph
    known: dict = {}
    evaluate(graph, graph.current["y"], known, query_context())
    assert known[graph.current["y"]].tolist() == [6.0, 6.0]


def test_evaluate_keeps_a_known_value() -> None:
    graph = Model({"x": laws.Normal()}).graph
    value = torch.tensor([1.0, 2.0])
    index = graph.current["x"]
    assert evaluate(graph, index, {index: value}, query_context()) is value


def test_evaluate_deep_expression() -> None:
    expr = Constant(0.0)
    for _ in range(5000):
        expr = expr + 1.0
    graph = Model({"x": expr}).graph
    assert evaluate(graph, graph.current["x"], {}, query_context()).tolist() == [5000.0] * 2


###########################################
#     Tests for compute_deterministic     #
###########################################


def test_compute_deterministic() -> None:
    graph = Model({"y": Constant(1.5) * 2.0}).graph
    value = compute_deterministic(graph, "y", graph.current["y"], {}, query_context())
    assert value.tolist() == [3.0, 3.0]


def test_compute_deterministic_missing_law() -> None:
    graph = Model({"x": laws.Normal()}).graph
    with pytest.raises(ValueError, match=r"cannot compute 'x': give its value"):
        compute_deterministic(graph, "x", graph.current["x"], {}, query_context())


def test_compute_deterministic_random_without_density() -> None:
    graph = Model({"x": walk()}).graph
    with pytest.raises(NotImplementedError, match=r"'x' has no density: it is random"):
        compute_deterministic(graph, "x", graph.current["x"], {}, query_context(time=3))
