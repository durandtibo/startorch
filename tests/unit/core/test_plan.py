from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Constant, Ref, Stream, Var
from startorch.core.expr import Context
from startorch.core.plan import Node, Plan, StreamPath, assign_paths, compute_node
from startorch.laws import Normal, Uniform
from startorch.temporal import Arange, Periodic

CPU = torch.device("cpu")


def context(num_examples: int = 2, length: int | None = None) -> Context:
    return Context(num_examples, CPU, Stream(1), length=length)


################################
#     Tests for StreamPath     #
################################


def test_stream_path_child() -> None:
    assert StreamPath(("a",), absolute=True).child("b") == StreamPath(("a", "b"), absolute=True)


def test_stream_path_resolve_relative() -> None:
    assert StreamPath(("a", "b")).resolve(Stream(1), Stream(2)) == Stream(1, ("a", "b"))


def test_stream_path_resolve_absolute() -> None:
    assert StreamPath(("a",), absolute=True).resolve(Stream(1), Stream(2)) == Stream(2, ("a",))


##################################
#     Tests for assign_paths     #
##################################


def test_assign_paths_first_use() -> None:
    u = Uniform()
    expr = Normal(mean=u, std=u)
    paths: dict = {}
    assign_paths(expr, paths)
    assert paths[id(u)] == StreamPath(("mean",))


def test_assign_paths_keeps_the_known_path() -> None:
    u = Uniform()
    paths = {id(u): StreamPath(("x",))}
    assign_paths(Normal(mean=u), paths, path=StreamPath(("y",)))
    assert paths[id(u)] == StreamPath(("x",))


def test_assign_paths_skips_references() -> None:
    ref = Ref("x")
    paths: dict = {}
    assign_paths(ref, paths)
    assert paths == {}


##########################
#     Tests for Plan     #
##########################


def compile_expr(expr: object, plan: Plan, **kwargs: object) -> int:
    paths: dict = {}
    assign_paths(expr, paths)
    return plan.add(expr, paths=paths, **{"inputs": {}, **kwargs})


def test_plan_add_shared_object_is_one_node() -> None:
    u = Uniform()
    plan = Plan()
    compile_expr(u - u, plan)
    # the two parameters of the uniform law, the law and the subtraction
    assert len(plan.nodes) == 4


def test_plan_add_input() -> None:
    plan = Plan()
    assert plan.add_input("x", Var("int")) == 0


def test_plan_add_reference_reads_the_input() -> None:
    plan = Plan()
    x = plan.add_input("x", Var("float"))
    assert compile_expr(Ref("x"), plan, inputs={"x": x}) == x


def test_plan_add_unknown_reference() -> None:
    with pytest.raises(ValueError, match=r"can only be read in a model"):
        compile_expr(Ref("x"), Plan())


def test_plan_add_alias_reads_the_input() -> None:
    u = Uniform()
    plan = Plan()
    x = plan.add_input("x", Var("float"))
    index = compile_expr(u * 2, plan, inputs={"x": x}, aliases={id(u): "x"})
    assert plan.nodes[index].inputs["0"] == x


def test_plan_add_scopes_are_independent() -> None:
    u = Uniform()
    plan = Plan()
    assert compile_expr(u, plan, scope="a/") != compile_expr(u, plan, scope="b/")


def test_plan_add_input_length() -> None:
    plan = Plan()
    compile_expr(Periodic(Arange(), 3), plan)
    assert [node.length for node in plan.nodes] == [3, None]


def test_plan_bind() -> None:
    plan = Plan()
    x = plan.add_input("x", Var("float"))
    y = compile_expr(Ref("x") * Constant(2.0), plan, inputs={"x": x})
    function = plan.bind(context(), Stream(1))
    assert objects_are_equal(function({x: torch.tensor([1.0, 3.0])})[y], torch.tensor([2.0, 6.0]))


def test_plan_bind_wrong_shape() -> None:
    plan = Plan()
    x = plan.add_input("x", Var("float"))
    compile_expr(abs(Ref("x")), plan, inputs={"x": x})
    function = plan.bind(context(), Stream(1))
    with pytest.raises(ValueError, match=r"has to give values of shape"):
        function({x: torch.ones(3)})


##################################
#     Tests for compute_node     #
##################################


def test_compute_node_repeats_over_time() -> None:
    node = Node(Constant(2.0), {}, Var("float", time=True))
    value = compute_node(node, {}, {}, context=context(length=3), stream=Stream(1))
    assert objects_are_equal(value, torch.full((2, 3), 2.0))


def test_compute_node_without_length() -> None:
    node = Node(Constant(2.0), {}, Var("float", time=True))
    with pytest.raises(ValueError, match=r"`length` is required"):
        compute_node(node, {}, {}, context=context(), stream=Stream(1))


def test_compute_node_wrong_kind() -> None:
    node = Node(Constant(2.0), {}, Var("int"))
    with pytest.raises(TypeError, match=r"values of kind 'int'"):
        compute_node(node, {}, {}, context=context(), stream=Stream(1))


def test_compute_node_no_check() -> None:
    node = Node(Constant(2.0), {}, Var("int"))
    value = compute_node(node, {}, {}, context=context(), stream=Stream(1), check=False)
    assert objects_are_equal(value, torch.full((2,), 2.0))
