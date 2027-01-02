from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Constant, Expr, Model, Ref, Shared, Stream, Var
from startorch.core.expr import Context, make_context
from startorch.core.plan import (
    NamePath,
    Node,
    Plan,
    _child,
    _compute_over_axes,
    _find_flags,
    _find_fused,
    _find_sizes,
    _intersect_axes,
    _keep_axis,
    _prefetch_noise,
    assign_paths,
    compute_node,
    execute,
    flatten_inputs,
    node_context,
    task_contexts,
)
from startorch.laws import Normal, Uniform
from startorch.processes import Arange, Periodic

CPU = torch.device("cpu")


def context(num_examples: int = 2, sizes: dict[str, int] | None = None) -> Context:
    return Context(num_examples, CPU, Stream(1), sizes=sizes or {})


##################################
#     Tests for assign_paths     #
##################################


def test_assign_paths_first_use() -> None:
    u = Uniform()
    expr = Normal(mean=u, std=u)
    paths: dict = {}
    assign_paths(expr, paths)
    assert paths[id(u)].names() == ("mean",)


def test_assign_paths_keeps_the_known_path() -> None:
    u = Uniform()
    paths = {id(u): NamePath(None, "x")}
    assign_paths(Normal(mean=u), paths, path=NamePath(None, "y"))
    assert paths[id(u)].names() == ("x",)


def test_assign_paths_skips_references() -> None:
    ref = Ref("x")
    paths: dict = {}
    assign_paths(ref, paths)
    assert paths == {}


def test_assign_paths_deep_expression() -> None:
    u = Uniform()
    expr = u
    for _ in range(2000):
        expr = expr + 1.0
    paths: dict = {}
    assign_paths(expr, paths)
    assert len(paths[id(u)].names()) == 2000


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
    assert [node.sizes for node in plan.nodes] == [{"time": 3}, None]


def test_plan_lower() -> None:
    plan = Plan()
    x = plan.add_input("x", Var("float"))
    y = compile_expr(Ref("x") * Constant(2.0), plan, inputs={"x": x})
    function = plan.lower(context(), Stream(1))
    assert objects_are_equal(function({x: torch.tensor([1.0, 3.0])})[y], torch.tensor([2.0, 6.0]))


def test_plan_lower_wrong_shape() -> None:
    plan = Plan()
    x = plan.add_input("x", Var("float"))
    compile_expr(abs(Ref("x")), plan, inputs={"x": x})
    function = plan.lower(context(), Stream(1))
    with pytest.raises(ValueError, match=r"has to give values of shape"):
        function({x: torch.ones(3)})


##################################
#     Tests for compute_node     #
##################################


def test_compute_node_repeats_over_time() -> None:
    node = Node(Constant(2.0), {}, Var("float", axes="time"))
    value = compute_node(node, {}, {}, context=context(sizes={"time": 3}), stream=Stream(1))
    assert objects_are_equal(value, torch.full((2, 3), 2.0))


def test_compute_node_without_length() -> None:
    node = Node(Constant(2.0), {}, Var("float", axes="time"))
    with pytest.raises(ValueError, match=r"is required"):
        compute_node(node, {}, {}, context=context(), stream=Stream(1))


def test_compute_node_wrong_kind() -> None:
    node = Node(Constant(2.0), {}, Var("int"))
    with pytest.raises(TypeError, match=r"values of kind 'int'"):
        compute_node(node, {}, {}, context=context(), stream=Stream(1))


def test_compute_node_no_check() -> None:
    node = Node(Constant(2.0), {}, Var("int"))
    value = compute_node(node, {}, {}, context=context(), stream=Stream(1), check=False)
    assert objects_are_equal(value, torch.full((2,), 2.0))


############################
#     Tests for _child     #
############################


def test_child() -> None:
    path = NamePath.from_names(["a", "b"])
    assert _child(Stream(1), path, {}) == Stream(1, ("a", "b"))


def test_child_empty_path() -> None:
    assert _child(Stream(1), None, {}) == Stream(1)


def test_child_keeps_the_found_streams() -> None:
    parent = NamePath(None, "a")
    found: dict = {}
    _child(Stream(1), NamePath(parent, "b"), found)
    assert found[id(parent)] == Stream(1, ("a",))


def test_child_starts_from_a_found_stream() -> None:
    parent = NamePath(None, "a")
    found = {id(parent): Stream(2, ("c",))}
    assert _child(Stream(1), NamePath(parent, "b"), found) == Stream(2, ("c", "b"))


##############################
#     Tests for NamePath     #
##############################


def test_name_path_names() -> None:
    assert NamePath(NamePath(None, "a"), "b").names() == ("a", "b")


def test_name_path_from_names() -> None:
    assert NamePath.from_names(["a", "b"]).names() == ("a", "b")


def test_name_path_from_names_empty() -> None:
    assert NamePath.from_names([]) is None


def test_name_path_repr() -> None:
    assert repr(NamePath(None, "a")) == "NamePath('a',)"


##################################
#     Tests for node_context     #
##################################


def test_node_context_without_sizes() -> None:
    call = context(sizes={"time": 3})
    assert node_context(call, Node(Constant(1.0), {}, Var("float"))) is call


def test_node_context_replaces_sizes_and_removes_masks() -> None:
    call = Context(
        2,
        CPU,
        Stream(1),
        sizes={"time": 3, "node": 2},
        masks={"time": torch.ones(2, 3), "node": torch.ones(2, 2)},
    )
    out = node_context(call, Node(Constant(1.0), {}, Var("float"), sizes={"time": 5}))
    assert (out.sizes, list(out.masks)) == ({"time": 5, "node": 2}, ["node"])


####################################
#     Tests for flatten_inputs     #
####################################


def test_flatten_inputs_keeps_the_axis_of_the_expression() -> None:
    flat = flatten_inputs(
        {"a": torch.tensor([[1, 2, 3]])},
        {"a": Var("int", axes="time")},
        axes=("node", "time"),
        axis="time",
        context=context(num_examples=1, sizes={"node": 2, "time": 3}),
    )
    assert (flat.values["a"].tolist(), flat.context.num_examples, flat.context.length) == (
        [[1, 2, 3], [1, 2, 3]],
        2,
        3,
    )


def test_flatten_inputs_repeats_the_mask() -> None:
    call = Context(
        1,
        CPU,
        Stream(1),
        sizes={"node": 2, "time": 2},
        masks={"time": torch.tensor([[True, False]])},
    )
    flat = flatten_inputs({}, {}, axes=("node", "time"), axis="time", context=call)
    assert flat.context.mask.tolist() == [[True, False], [True, False]]


def test_flatten_inputs_restore_gives_the_axes() -> None:
    flat = flatten_inputs(
        {}, {}, axes=("time", "node"), axis=None, context=context(sizes={"time": 3, "node": 2})
    )
    assert flat.restore(torch.zeros(flat.context.num_examples)).shape == (2, 3, 2)


#################################
#     Tests for _find_sizes     #
#################################


def test_find_sizes() -> None:
    assert _find_sizes(context(sizes={"time": 3}), ("time",)) == {"time": 3}


def test_find_sizes_missing() -> None:
    with pytest.raises(ValueError, match=r"size of the axes \['node'\] is required"):
        _find_sizes(context(), ("node", "node"))


################################
#     Tests for _keep_axis     #
################################


def test_keep_axis() -> None:
    variables = {"a": Var("int", axes=("node", "time")), "b": Var("int", axes="node")}
    assert _keep_axis(variables, "time") == {"a": Var("int", axes="time"), "b": Var("int")}


def test_keep_axis_none() -> None:
    assert _keep_axis({"a": Var("int", axes="node")}, None) == {"a": Var("int")}


########################################
#     Tests for _compute_over_axes     #
########################################


def test_compute_over_axes_two_axes() -> None:
    node = Node(Constant(2.0), {}, Var("float", axes=("node", "time")))
    value = _compute_over_axes(
        node, {}, {}, context=context(sizes={"node": 3, "time": 4}), stream=Stream(1)
    )
    assert torch.equal(value, torch.full((2, 3, 4), 2.0))


#####################################
#     Tests for _intersect_axes     #
#####################################


@pytest.mark.parametrize(
    ("axes", "axis", "expected"),
    [
        (("node", "time"), None, ()),
        (("node", "time"), "time", ("time",)),
        (("node", "node"), "node", ("node",)),
        (("node", "time", "node"), ("node", "node"), ("node", "node")),
        (("node",), ("node", "node"), ("node",)),
    ],
)
def test_intersect_axes(axes: tuple, axis: object, expected: tuple) -> None:
    assert _intersect_axes(axes, axis) == expected


def test_flatten_inputs_keeps_two_axes() -> None:
    flat = flatten_inputs(
        {"a": torch.zeros(1, 3, 2, 3)},
        {"a": Var("float", axes=("node", "time", "node"))},
        axes=("node", "time", "node"),
        axis=("node", "node"),
        context=context(num_examples=1, sizes={"node": 3, "time": 2}),
    )
    assert flat.values["a"].shape == (2, 3, 3)


def test_plan_lower_given_node_is_not_computed() -> None:
    model = Model({"x": Normal()})
    context = make_context(2, rng=1, device="cpu")
    index = model._current["x"]
    program = model._plan.lower(context, context.stream, given={index})
    values = program({index: torch.tensor([1.0, 2.0])})
    assert values[index].tolist() == [1.0, 2.0]


#######################################
#     Tests for the fused noise       #
#######################################


def noise_plan() -> tuple[Plan, int, int]:
    plan, paths = Plan(), {}
    first, second = Normal(), Uniform()
    assign_paths(first, paths)
    x = plan.add(first, inputs={}, paths=paths)
    assign_paths(second, paths)
    return plan, x, plan.add(second, inputs={}, paths=paths)


def test_find_fused() -> None:
    plan, x, y = noise_plan()
    streams = [Stream(i) for i in range(len(plan.nodes))]
    context = Context(1, torch.device("cpu"), Stream(1))
    found = _find_fused(plan.nodes, streams, [context] * len(plan.nodes))
    assert [item[0] for item in found] == [x, y]


def test_prefetch_noise() -> None:
    plan, x, y = noise_plan()
    context = Context(1, torch.device("cpu"), Stream(1))
    noise: dict = {}
    _prefetch_noise(
        [(x, Stream(1), context, plan.nodes[x]), (y, Stream(2), context, plan.nodes[y])], noise
    )
    assert list(noise) == [Stream(1), Stream(2)]


def test_prefetch_noise_single_law() -> None:
    plan, x, _ = noise_plan()
    context = Context(1, torch.device("cpu"), Stream(1))
    noise: dict = {}
    _prefetch_noise([(x, Stream(1), context, plan.nodes[x])], noise)
    assert noise == {}


###################################
#     Tests for shared values     #
###################################


def shared_plan(expr: Expr) -> tuple[Plan, int]:
    plan, paths = Plan(), {}
    assign_paths(expr, paths)
    return plan, plan.add(expr, inputs={}, paths=paths)


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (Shared(Normal()), True),
        (Shared(Normal()) * 2.0, True),
        (Shared(Normal()) + Normal(), False),
        (Normal(mean=Shared(Normal())), False),
        (Constant(1.0), False),
    ],
)
def test_plan_add_shared(expr: Expr, expected: bool) -> None:
    plan, index = shared_plan(expr)
    assert plan.nodes[index].var.shared is expected


def test_plan_add_shared_reads_a_value_of_each_example() -> None:
    plan = Plan()
    x = plan.add_input("x", Var("float", random=True))
    expr, paths = Shared(Ref("x")), {}
    assign_paths(expr, paths)
    with pytest.raises(ValueError, match=r"A shared value cannot read 'x'"):
        plan.add(expr, inputs={"x": x}, paths=paths)


def test_plan_read_constant() -> None:
    plan = Plan()
    x = plan.add_input("x", Var("float"))
    assert plan._read(x, "x", shared=True) == x


def test_plan_lower_only() -> None:
    plan, index = shared_plan(Normal())
    context = Context(1, torch.device("cpu"), Stream(1))
    values = plan.lower(context, context.stream, only=frozenset())({})
    assert values == [None] * (index + 1)


def test_task_contexts_without_tasks() -> None:
    context = Context(2, torch.device("cpu"), Stream(1), indices=torch.arange(2))
    examples, shared = task_contexts(context, None, Stream(2))
    assert (examples is context, shared.num_examples, shared.stream) == (True, 1, Stream(2))


def test_task_contexts_without_indices() -> None:
    context = Context(2, torch.device("cpu"), Stream(1))
    examples, _ = task_contexts(context, torch.arange(2), Stream(1))
    assert examples.indices.tolist() == [0, 1, 0, 1]


@pytest.mark.parametrize("num_examples", [0, 3])
def test_execute(num_examples: int) -> None:
    plan, index = shared_plan(Shared(Normal()) + Normal())
    context = Context(
        num_examples, torch.device("cpu"), Stream(1), indices=torch.arange(num_examples)
    )
    values = execute(plan, *task_contexts(context, torch.arange(2), Stream(1)))
    assert values[index].shape == (2 * num_examples,)


def test_execute_given() -> None:
    plan, index = shared_plan(Shared(Normal()) * 2.0)
    context = Context(2, torch.device("cpu"), Stream(1), indices=torch.arange(2))
    shared_node = next(iter(plan.nodes[index].inputs.values()))
    values = execute(
        plan, *task_contexts(context, None, Stream(1)), given={shared_node: torch.tensor([3.0])}
    )
    assert values[index].tolist() == [6.0]


def test_flatten_inputs_tasks() -> None:
    context = Context(
        2, torch.device("cpu"), Stream(1), tasks=torch.tensor([0, 1]), sizes={"node": 2, "t": 3}
    )
    flat = flatten_inputs({}, {}, axes=("node", "t"), axis=None, context=context)
    assert flat.context.tasks.tolist() == [0, 1, 0, 1, 0, 1]


@pytest.mark.parametrize(
    ("draws", "variables", "expected"),
    [
        (False, [], (False, False)),
        (True, [], (True, False)),
        (False, [Var("float", shared=True), Var("float")], (False, True)),
        (False, [Var("float", shared=True), Var("float", random=True)], (True, False)),
        (True, [Var("float", shared=True)], (True, False)),
        (False, [Var("float", shared=True, random=True)], (True, True)),
    ],
)
def test_find_flags(draws: bool, variables: list[Var], expected: tuple[bool, bool]) -> None:
    assert _find_flags(draws, variables) == expected


######################################
#     Tests for Plan._lower_node     #
######################################


@pytest.mark.parametrize("check", [True, False])
def test_plan_lower_node(check: bool) -> None:
    plan = Plan()
    x = plan.add_input("x", Var("float"))
    y = compile_expr(abs(Ref("x")), plan, inputs={"x": x})
    function = plan._lower_node(plan.nodes[y], context=context(), stream=Stream(1), check=check)
    assert objects_are_equal(function(torch.tensor([-1.0, 2.0])), torch.tensor([1.0, 2.0]))


def test_plan_lower_node_checks_the_value() -> None:
    plan = Plan()
    x = plan.add_input("x", Var("float"))
    y = compile_expr(abs(Ref("x")), plan, inputs={"x": x})
    function = plan._lower_node(plan.nodes[y], context=context(), stream=Stream(1), check=True)
    with pytest.raises(ValueError, match=r"has to give values of shape"):
        function(torch.ones(3))


def test_plan_lower_computes_the_constants_once() -> None:
    plan = Plan()
    index = compile_expr((Constant(1.0) + 2.0) * 3.0, plan)
    program = plan.lower(context(), Stream(1))
    assert (program.instructions, program({})[index].tolist()) == ((), [9.0, 9.0])
