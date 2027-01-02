from __future__ import annotations

from collections import deque
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch import shared
from startorch.core import Expr, Model, Ref, Stream, Var
from startorch.core.expr import Context, make_context, unwrap
from startorch.core.plan import Plan, assign_paths
from startorch.corruptions import outliers
from startorch.laws import Normal, Poisson, Uniform
from startorch.ops import Argmax, Sum
from startorch.processes import Lags, Position, Prev, Scan, lags, position, prev
from startorch.processes.scan import _broadcasts_to, _check_no_shared, _Graph, _has_shared, _hoist
from startorch.queries.inputs import NodeInputs

CPU = torch.device("cpu")


def counter() -> Scan:
    return Scan(init={"x": 0.0}, step={"x": prev("x") + 1}, output="x")


def walk(**kwargs: int) -> Scan:
    return Scan(init={"x": 0.0}, step={"x": prev("x") + Normal()}, output="x", **kwargs)


##########################
#     Tests for Prev     #
##########################


def test_prev_key() -> None:
    assert Prev("x").key == "prev:x"


def test_prev_repr() -> None:
    assert repr(prev("x")) == "Prev(name='x')"


def test_prev_is_not_unwrapped() -> None:
    value = Prev("x")
    assert unwrap(value) is value


def test_prev_outside_scan() -> None:
    with pytest.raises(ValueError, match=r"can only be read in the step of a Scan"):
        Prev("x").infer({})


def test_prev_in_a_model() -> None:
    with pytest.raises(ValueError, match=r"can only be read in the step of a Scan"):
        Model({"x": 1.0, "y": prev("x")})


##########################
#     Tests for Lags     #
##########################


def test_lags_key() -> None:
    assert Lags("x", 3).key == "lags:3:x"


def test_lags_num() -> None:
    assert lags("x", 3).num == 3


def test_lags_repr() -> None:
    assert repr(lags("x", 2)) == "Lags(name='x', num=2)"


def test_lags_incorrect_num() -> None:
    with pytest.raises(ValueError, match=r"num"):
        Lags("x", 0)


def test_lags_outside_scan() -> None:
    with pytest.raises(ValueError, match=r"can only be read in the step of a Scan"):
        Lags("x", 2).infer({})


##########################
#     Tests for Scan     #
##########################


def test_scan_sample() -> None:
    assert objects_are_equal(
        counter().sample(2, sizes={"time": 3}), torch.tensor([[1.0, 2.0, 3.0]] * 2)
    )


def test_scan_lags_order() -> None:
    step = {"x": lags("x", 2) @ torch.tensor([10.0, 1.0])}
    values = Scan(init={"x": 1.0}, step=step, output="x").sample(1, sizes={"time": 2})
    assert objects_are_equal(values, torch.tensor([[11.0, 111.0]]))


def test_scan_variables_of_the_step_in_any_order() -> None:
    step = {"y": Ref("x") * 2, "x": prev("x") + 1}
    values = Scan(init={"x": 0.0}, step=step, output="y").sample(1, sizes={"time": 3})
    assert objects_are_equal(values, torch.tensor([[2.0, 4.0, 6.0]]))


def test_scan_warmup() -> None:
    scan = Scan(init={"x": 0.0}, step={"x": prev("x") + 1}, output="x", warmup=5)
    assert objects_are_equal(scan.sample(1, sizes={"time": 2}), torch.tensor([[6.0, 7.0]]))


def test_scan_is_causal() -> None:
    assert objects_are_equal(
        walk().sample(3, sizes={"time": 40}, rng=1)[:, :17],
        walk().sample(3, sizes={"time": 17}, rng=1),
    )


def test_scan_draws_new_values_at_each_step() -> None:
    scan = Scan(init={}, step={"x": Normal()}, output="x")
    assert scan.sample(1, sizes={"time": 50}, rng=1).unique().numel() == 50


def test_scan_keeps_the_noise_when_a_parameter_changes() -> None:
    def make(scale: float) -> Scan:
        return Scan(init={}, step={"x": Normal(std=scale)}, output="x")

    assert torch.allclose(
        make(2.0).sample(3, sizes={"time": 5}, rng=1),
        2 * make(1.0).sample(3, sizes={"time": 5}, rng=1),
    )


@pytest.mark.parametrize(
    "step",
    [prev("x") + Poisson(3.0), prev("x") + outliers(1.0, rate=0.5, scale=1.0)[0]],
    ids=["law", "corruption"],
)
def test_scan_random_steps_differ(step: object) -> None:
    init = 0 if isinstance(step.inputs["1"], Poisson) else 0.0
    values = Scan(init={"x": init}, step={"x": step}, output="x").sample(
        1, sizes={"time": 30}, rng=1
    )
    assert values.diff(dim=1).unique().numel() > 1


def test_scan_event_shape() -> None:
    scan = Scan(init={"x": 0.0}, step={"x": prev("x") + Normal(shape=(3,))}, output="x")
    assert scan.sample(2, sizes={"time": 4}).shape == (2, 4, 3)


@pytest.mark.parametrize(("num_examples", "length"), [(0, 4), (2, 0)])
def test_scan_empty(num_examples: int, length: int) -> None:
    assert walk().sample(num_examples, sizes={"time": length}).shape == (num_examples, length)


def test_scan_external_variables() -> None:
    model = Model(
        {
            "a": 10.0,
            "u": Uniform(1.0, 1.0, axes="time"),
            "x": Scan(init={"x": 0.0}, step={"x": prev("x") + "a" + "u"}, output="x"),
        }
    )
    assert objects_are_equal(
        model.sample(1, sizes={"time": 3})["x"], torch.tensor([[11.0, 22.0, 33.0]])
    )


def test_scan_diverges() -> None:
    scan = Scan(init={"x": 1.0}, step={"x": prev("x") * 1e30}, output="x")
    with pytest.raises(ValueError, match=r"diverges"):
        scan.sample(1, sizes={"time": 5})


def test_scan_missing_length() -> None:
    with pytest.raises(ValueError, match=r"is required"):
        walk().sample(2)


def test_scan_configuration() -> None:
    scan = walk(warmup=2)
    resolved = Scan.resolve(scan.to_config())
    assert objects_are_equal(
        resolved.sample(3, sizes={"time": 5}, rng=1), scan.sample(3, sizes={"time": 5}, rng=1)
    )


def test_scan_inputs_are_the_same_objects() -> None:
    scan = Scan(init={"x": 0.0}, step={"x": prev("x") + "a"}, output="x")
    assert [id(expr) for expr in scan.inputs.values()] == [
        id(expr) for expr in scan.inputs.values()
    ]


def test_scan_inputs() -> None:
    scan = Scan(init={"x": 0.0}, step={"x": prev("x") + "a"}, output="x")
    assert list(scan.inputs) == ["init.x", "external.a"]


def test_scan_infer() -> None:
    scan = Scan(init={"x": 0}, step={"x": prev("x") + 1}, output="x")
    assert scan.infer({"init.x": Var("int")}) == Var("int", axes="time")


def test_scan_compute_without_length() -> None:
    with pytest.raises(ValueError, match=r"is required"):
        counter().compute({}, {}, context=Context(1, CPU, Stream(1)), stream=Stream(1))


def test_scan_describe() -> None:
    assert counter()._describe({"init.x": Var("float")}).variables == {"x": Var("float")}


def test_scan_describe_step() -> None:
    graph = counter()._describe_step({"x": Var("float", (2,))}, {})
    assert graph.variables == {"x": Var("float", (2,))}


def test_scan_run() -> None:
    scan = counter()
    variables = {"init.x": Var("float")}
    steps = scan._run(
        {"init.x": torch.zeros(1)},
        variables,
        scan._describe(variables),
        2,
        context=Context(1, CPU, Stream(1), length=2),
        stream=Stream(1),
    )
    assert objects_are_equal(list(steps), [torch.tensor([1.0]), torch.tensor([2.0])])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"init": {}, "step": {}, "output": "x"}, r"step"),
        ({"init": {}, "step": {"x": 1.0}, "output": "y"}, r"`output` has to be"),
        ({"init": {}, "step": {"x": prev("x")}, "output": "x"}, r"has to be in `init`"),
        ({"init": {"y": 0.0}, "step": {"x": prev("y")}, "output": "x"}, r"has to be in `init`"),
        ({"init": {"x": 0.0}, "step": {"x": 1.0}, "output": "x"}, r"is never read"),
        ({"init": {}, "step": {"x": Ref("y"), "y": Ref("x")}, "output": "x"}, r"cycle"),
        ({"init": {}, "step": {"x": 1.0}, "output": "x", "warmup": -1}, r"warmup"),
    ],
)
def test_scan_incorrect_arguments(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Scan(**kwargs)


def test_scan_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"init"):
        Scan(init=1.0, step={"x": 1.0}, output="x")


def test_scan_init_of_another_kind() -> None:
    scan = Scan(init={"x": 0}, step={"x": prev("x") + 1.0}, output="x")
    with pytest.raises(TypeError, match=r"has the kind 'int'"):
        Model({"x": scan})


@pytest.mark.parametrize("init", [torch.zeros(2), Normal(axes="time")], ids=["shape", "time"])
def test_scan_incorrect_init(init: object) -> None:
    scan = Scan(init={"x": init}, step={"x": prev("x") * torch.ones(3)}, output="x")
    with pytest.raises(ValueError, match=r"init|broadcast"):
        Model({"x": scan})


def test_scan_init_that_does_not_broadcast() -> None:
    scan = Scan(init={"x": torch.zeros(3)}, step={"x": Argmax()(prev("x")) * 1.0}, output="x")
    with pytest.raises(ValueError, match=r"does not broadcast"):
        Model({"x": scan})


def test_scan_temporal_variable_of_the_step() -> None:
    scan = Scan(init={}, step={"x": Normal(axes="time")}, output="x")
    with pytest.raises(ValueError, match=r"cannot have an axis"):
        Model({"x": scan})


def test_scan_warmup_with_temporal_external_variable() -> None:
    scan = Scan(init={}, step={"x": Ref("u")}, output="x", warmup=1)
    with pytest.raises(ValueError, match=r"`warmup` needs values"):
        Model({"u": Normal(axes="time"), "x": scan})


@pytest.mark.parametrize(
    ("shape", "target", "expected"),
    [((), (3,), True), ((1,), (3,), True), ((3,), (), False), ((2,), (3,), False)],
)
def test_broadcasts_to(shape: tuple[int, ...], target: tuple[int, ...], expected: bool) -> None:
    assert _broadcasts_to(shape, target) is expected


def test_scan_over_time() -> None:
    assert counter().axis == "time"


def test_scan_sample_shared_object_of_the_step_is_one_value() -> None:
    noise = Normal()
    scan = Scan(init={"x": 0.0}, step={"x": noise - noise + prev("x") * 0}, output="x")
    assert scan.sample(2, sizes={"time": 3}, rng=1).tolist() == [[0.0] * 3, [0.0] * 3]


def test_scan_sample_step_variable_used_by_its_object() -> None:
    noise = Normal()
    scan = Scan(
        init={"x": 0.0},
        step={"y": noise - noise.resolve(noise), "z": noise, "x": noise + prev("x") * 0 - Ref("z")},
        output="x",
    )
    assert scan.sample(2, sizes={"time": 3}, rng=1).tolist() == [[0.0] * 3, [0.0] * 3]


def test_scan_step_variables_of_one_object() -> None:
    noise = Normal()
    scan = Scan(init={}, step={"z": noise, "y": noise, "x": Ref("y") - Ref("z")}, output="x")
    assert scan.sample(2, sizes={"time": 3}, rng=1).tolist() == [[0.0] * 3, [0.0] * 3]


def test_scan_draws_with_a_random_step() -> None:
    assert Scan(init={"x": 0.0}, step={"x": prev("x") + Normal()}, output="x").draws


def test_scan_draws_with_a_deterministic_step() -> None:
    assert not Scan(init={"x": Normal()}, step={"x": prev("x") + 1.0}, output="x").draws


def test_scan_step() -> None:
    step = prev("x") + 1.0
    assert Scan(init={"x": 0.0}, step={"x": step}, output="x").step == {"x": step}


#######################################
#     Tests for the density of Scan   #
#######################################


def walk_scan(**kwargs: object) -> Scan:
    return Scan(init={"x": 0.0}, step={"x": prev("x") + Normal()}, output="x", **kwargs)


def density_inputs(scan: Scan) -> tuple[NodeInputs, Context]:
    graph = Model({"x": scan}).graph
    context = make_context(2, sizes={"time": 3}, rng=0, device="cpu")
    inputs = NodeInputs(graph, "x", graph.current["x"], {}, context)
    return inputs, replace(context, sizes={})


def test_scan_feed_steps_external_and_lags() -> None:
    scan = Scan(
        init={"x": 0.0},
        step={"x": lags("x", 2)[0] + Ref("u") + Ref("c")},
        output="x",
    )
    graph = Model(
        {"u": Normal(axes="time"), "c": Normal(), "x": scan},
    ).graph
    node = graph.plan.nodes[graph.current["x"]]
    variables = {key: graph.plan.nodes[i].var for key, i in node.inputs.items()}
    described = scan._describe(variables)
    values = {
        "init.x": torch.zeros(1),
        "external.u": torch.tensor([[1.0, 2.0]]),
        "external.c": torch.tensor([3.0]),
    }
    history = scan._start_history(values, described, 1)
    env = scan._feed_steps(values, variables, described, history)(1)
    assert objects_are_equal(
        env,
        {
            described.inputs["u"]: torch.tensor([2.0]),
            described.inputs["c"]: torch.tensor([3.0]),
            described.inputs["lags:2:x"]: torch.zeros(1, 2),
        },
    )


def test_scan_start_history() -> None:
    scan = walk_scan()
    inputs, _ = density_inputs(scan)
    graph = scan._describe(inputs.variables)
    history = scan._start_history({"init.x": torch.zeros(2)}, graph, 2)
    assert objects_are_equal({k: list(v) for k, v in history.items()}, {"x": [torch.zeros(2)]})


def test_scan_feed_steps() -> None:
    scan = walk_scan()
    inputs, _ = density_inputs(scan)
    graph = scan._describe(inputs.variables)
    values = {"init.x": torch.ones(2)}
    history = scan._start_history(values, graph, 2)
    env = scan._feed_steps(values, inputs.variables, graph, history)(0)
    assert objects_are_equal(env, {graph.inputs["prev:x"]: torch.ones(2)})


def test_scan_log_density() -> None:
    scan = walk_scan()
    inputs, _ = density_inputs(scan)
    # three increments of 0: log N(0; 0, 1) for each step
    assert objects_are_allclose(
        scan.log_density(torch.zeros(2, 3), inputs), torch.full((2, 3), -0.9189385)
    )


def test_scan_log_density_no_step() -> None:
    scan = walk_scan()
    inputs, _ = density_inputs(scan)
    assert scan.log_density(torch.zeros(2, 0), inputs).shape == (2, 0)


def test_scan_log_density_warmup() -> None:
    scan = walk_scan(warmup=1)
    inputs, _ = density_inputs(scan)
    with pytest.raises(NotImplementedError, match=r"steps of the warmup are not observed"):
        scan.log_density(torch.zeros(2, 3), inputs)


def test_scan_log_density_random_init() -> None:
    scan = Scan(init={"x": Normal()}, step={"x": prev("x") + Normal()}, output="x")
    inputs, _ = density_inputs(scan)
    with pytest.raises(NotImplementedError, match=r"its input 'init.x' is random"):
        scan.log_density(torch.zeros(2, 3), inputs)


@pytest.mark.parametrize("method", ["_all_steps_density", "_each_step_density"])
def test_scan_density_of_each_step(method: str) -> None:
    scan = walk_scan()
    inputs, context = density_inputs(scan)
    graph = scan._describe(inputs.variables)
    density = getattr(scan, method)(
        torch.zeros(2, 3), {"init.x": torch.zeros(2)}, graph, inputs=inputs, context=context
    )
    assert objects_are_allclose(density, torch.full((2, 3), -0.9189385))


def test_scan_log_density_past_not_found() -> None:
    scan = Scan(
        init={"x": 0.0, "hidden": 0.0},
        step={"hidden": prev("hidden") + Normal(), "x": prev("x") + prev("hidden") + Normal()},
        output="x",
    )
    inputs, _ = density_inputs(scan)
    with pytest.raises(NotImplementedError, match=r"the past of 'hidden' cannot be found"):
        scan.log_density(torch.zeros(2, 3), inputs)


def test_scan_log_density_external_without_time() -> None:
    scan = Scan(init={"x": 0.0}, step={"x": prev("x") + Normal(mean="drift")}, output="x")
    model = Model({"drift": 1.0, "x": scan})
    # three increments equal to the drift: 3 log N(0; 0, 1)
    density = model.log_prob({"x": torch.tensor([[1.0, 2.0, 3.0]])})
    assert objects_are_allclose(density, torch.tensor([-2.7568155]))


###########################
#     Tests for _hoist    #
###########################


def hoisted_of(
    step: Expr, num_steps: int
) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    scan = Scan(init={"x": 0.0}, step={"x": step}, output="x")
    inputs, context = density_inputs(scan)
    graph = scan._describe(inputs.variables)
    return _hoist(graph.plan, num_steps, fixed={}, temporal={}, context=context, stream=Stream(1))


def test_hoist_law_and_operation() -> None:
    static, per_step = hoisted_of(prev("x") + Normal() * 2.0, 4)
    assert (static, [value.shape for value in per_step.values()]) == ({}, [(2, 4), (2, 4)])


def test_hoist_no_step() -> None:
    assert hoisted_of(prev("x") + Normal(), 0) == ({}, {})


def test_hoist_law_that_reads_the_past() -> None:
    assert hoisted_of(Normal(mean=prev("x")), 4) == ({}, {})


def test_hoist_law_and_operation_of_externals() -> None:
    plan = Plan()
    rate = plan.add_input("rate", Var("float"))
    scale = plan.add_input("scale", Var("float"))
    expr, paths = Poisson(rate=Ref("rate")) + Ref("scale") * 2.0, {}
    assign_paths(expr, paths)
    index = plan.add(expr, inputs={"rate": rate, "scale": scale}, paths=paths)
    context = Context(2, CPU, Stream(1), loop={})
    _, per_step = _hoist(
        plan,
        3,
        fixed={scale: torch.tensor([1.0, 2.0])},
        temporal={rate: torch.full((2, 3), 1e-9)},
        context=context,
        stream=Stream(1),
    )
    # a Poisson of a tiny rate gives 0
    assert objects_are_equal(per_step[index], torch.tensor([[2.0, 2.0, 2.0], [4.0, 4.0, 4.0]]))


def test_hoist_operation_that_is_the_same_at_each_step() -> None:
    plan = Plan()
    x = plan.add_input("x", Var("float"))
    expr, paths = Ref("x") * 2.0, {}
    assign_paths(expr, paths)
    index = plan.add(expr, inputs={"x": x}, paths=paths)
    static, per_step = _hoist(
        plan,
        3,
        fixed={x: torch.tensor([1.0, 2.0])},
        temporal={},
        context=Context(2, CPU, Stream(1), loop={}),
        stream=Stream(1),
    )
    assert (objects_are_equal(static[index], torch.tensor([2.0, 4.0])), per_step) == (True, {})


def test_scan_meta_device() -> None:
    scan = walk_scan()
    assert scan.sample(2, sizes={"time": 3}, rng=1, device="meta").is_meta


def test_scan_step_with_shared_value() -> None:
    with pytest.raises(ValueError, match=r"step of 'x' cannot have a shared value"):
        Scan(init={"x": 0.0}, step={"x": prev("x") + shared(1.0)}, output="x")


def test_check_no_shared() -> None:
    with pytest.raises(ValueError, match=r"cannot have a shared value"):
        _check_no_shared({"x": shared(1.0) + 1.0})


@pytest.mark.parametrize(("expr", "expected"), [(shared(1.0) + 1.0, True), (Normal(), False)])
def test_has_shared(expr: Expr, expected: bool) -> None:
    assert _has_shared(expr) is expected


@pytest.mark.parametrize(
    "scan",
    [
        Scan(init={"x": 0.0}, step={"x": prev("x") + Normal()}, output="x", warmup=1),
        Scan(init={"x": 0.0}, step={"x": Sum()(lags("x", 2))}, output="x"),
        Scan(init={"x": 0.0}, step={"x": prev("x") + Ref("u")}, output="x"),
    ],
)
def test_scan_has_no_transition(scan: Scan) -> None:
    assert not scan.has_transition


def test_scan_initial_state() -> None:
    state = walk_scan().initial_state(
        {"init.x": torch.tensor(2.0).expand(3)}, {"init.x": Var("float")}, 3
    )
    assert state.tolist() == [2.0, 2.0, 2.0]


def test_scan_next_state() -> None:
    scan = Scan(init={"x": 0.0}, step={"x": prev("x") + 1.0}, output="x")
    context = make_context(2, rng=0, device="cpu")
    state = scan.next_state(
        torch.tensor([1.0, 2.0]),
        {"init.x": torch.zeros(2)},
        {"init.x": Var("float")},
        context=context,
        stream=context.stream,
    )
    assert state.tolist() == [2.0, 3.0]


def test_scan_check_transition_incorrect() -> None:
    scan = Scan(init={"x": 0.0}, step={"x": prev("x") + Ref("u")}, output="x")
    with pytest.raises(NotImplementedError, match=r"previous value of its output"):
        scan._check_transition()


################################
#     Tests for _accumulate    #
################################


def accumulate(
    step: Expr, fixed: torch.Tensor, *, init: float = 1.0, num_steps: int = 3
) -> list[torch.Tensor] | None:
    scan = Scan(init={"x": init}, step={"x": step}, output="x")
    plan = Plan()
    inputs = {key: plan.add_input(key, Var("float")) for key in ("prev:x", "a")}
    paths: dict = {}
    assign_paths(step, paths)
    index = plan.add(step, inputs={"prev:x": inputs["prev:x"], "a": inputs["a"]}, paths=paths)
    graph = _Graph({}, plan, inputs, {"x": index})
    history = {"x": deque([torch.full((2,), init)], maxlen=1)}
    found = scan._accumulate(graph, num_steps, history, {inputs["a"]: fixed}, {})
    return None if found is None else [found[index], found[inputs["prev:x"]]]


def test_scan_accumulate_sum() -> None:
    assert objects_are_equal(
        accumulate(prev("x") + Ref("a"), torch.tensor([1.0, 2.0])),
        [
            torch.tensor([[2.0, 3.0, 4.0], [3.0, 5.0, 7.0]]),
            torch.tensor([[1.0, 2.0, 3.0], [1.0, 3.0, 5.0]]),
        ],
    )


def test_scan_accumulate_product() -> None:
    assert objects_are_equal(
        accumulate(prev("x") * Ref("a"), torch.tensor([2.0, 3.0])),
        [
            torch.tensor([[2.0, 4.0, 8.0], [3.0, 9.0, 27.0]]),
            torch.tensor([[1.0, 2.0, 4.0], [1.0, 3.0, 9.0]]),
        ],
    )


def test_scan_accumulate_no_step() -> None:
    assert accumulate(prev("x") + Ref("a"), torch.zeros(2), num_steps=0) is None


def test_scan_accumulate_other_recurrence() -> None:
    assert accumulate(prev("x") - Ref("a"), torch.zeros(2)) is None


def test_scan_accumulate_lags() -> None:
    scan = Scan(init={"x": 0.0}, step={"x": Sum()(lags("x", 2))}, output="x")
    assert scan._accumulate(_Graph({}, Plan(), {}, {}), 3, {}, {}, {}) is None


@pytest.mark.parametrize(
    "step",
    [
        {"x": prev("x") + Normal() * 0.5 + 1.0},
        {"x": prev("x") * Uniform(0.9, 1.1)},
        # another variable reads the past of the accumulated one
        {"y": prev("x") * 2.0, "x": prev("x") + Normal()},
        {"x": prev("x") + Normal(), "y": Ref("x") * 2.0},
    ],
)
def test_scan_accumulated_gives_the_values_of_the_loop(step: dict) -> None:
    scan = Scan(init={"x": 1.0}, step=step, output="y" if "y" in step else "x")
    batched = scan.sample(2, sizes={"time": 20}, rng=1)
    with patch("startorch.processes.scan.find_accumulation", return_value=None):
        looped = scan.sample(2, sizes={"time": 20}, rng=1)
    assert objects_are_allclose(batched, looped)


##############################
#     Tests for Position     #
##############################


def test_position_key() -> None:
    assert Position("time").key == "position:time"


def test_position_infer() -> None:
    with pytest.raises(ValueError, match=r"can only be read in the step of a Scan"):
        Position("time").infer({})


def test_position_factory() -> None:
    assert repr(position("node")) == "Position(name='node')"


def test_position_incorrect_name() -> None:
    with pytest.raises(TypeError, match=r"name"):
        position(1)


def test_scan_position() -> None:
    scan = Scan(init={"x": 0}, step={"x": prev("x") * 0 + position("time")}, output="x")
    assert scan.sample(2, sizes={"time": 3}).tolist() == [[0, 1, 2], [0, 1, 2]]


def test_scan_position_warmup() -> None:
    scan = Scan(init={"x": 0}, step={"x": prev("x") + position("time")}, output="x", warmup=2)
    # the positions of the warmup are -2 and -1
    assert scan.sample(1, sizes={"time": 3}).tolist() == [[-3, -2, 0]]


def test_scan_position_of_another_dimension() -> None:
    with pytest.raises(ValueError, match=r"`position` has to name the dimension"):
        Scan(init={"x": 0}, step={"x": prev("x") + position("node")}, output="x")


def test_scan_position_has_no_transition() -> None:
    scan = Scan(init={"x": 0}, step={"x": prev("x") + position("time")}, output="x")
    assert not scan.has_transition


def test_scan_position_log_density() -> None:
    mean = position("time") * 1.0
    model = Model({"x": Scan(init={}, step={"x": Normal(mean=mean)}, output="x")})
    log_prob = model.log_prob({"x": torch.tensor([[0.0, 1.0, 2.0]])})
    # three standard Normal densities at 0
    assert objects_are_allclose(log_prob, torch.tensor([-2.756815599614018]))


def test_scan_position_log_density_each_step() -> None:
    step = {"x": prev("y") + Normal(mean=position("time") * 1.0), "y": Ref("x") * 1.0}
    model = Model({"x": Scan(init={"y": 0.0}, step=step, output="x")})
    log_prob = model.log_prob({"x": torch.tensor([[0.0, 1.0, 3.0]])})
    assert objects_are_allclose(log_prob, torch.tensor([-2.756815599614018]))


def test_scan_over() -> None:
    scan = Scan(init={"x": 0}, step={"x": prev("x") + 1}, output="x", over="node")
    assert scan.sample(1, sizes={"node": 3}).tolist() == [[1, 2, 3]]


def test_scan_over_missing_size() -> None:
    scan = Scan(init={"x": 0}, step={"x": prev("x") + 1}, output="x", over="node")
    with pytest.raises(ValueError, match=r"node"):
        scan.sample(1)


def test_scan_over_reads_the_current_value() -> None:
    model = Model(
        {
            "cost": Normal(axes="node"),
            "total": Scan(
                init={"x": 0.0}, step={"x": prev("x") + Ref("cost")}, output="x", over="node"
            ),
        }
    )
    values = model.sample(2, sizes={"node": 4}, rng=1)
    assert objects_are_allclose(values["total"], values["cost"].cumsum(dim=1))


def test_scan_over_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"over"):
        Scan(init={"x": 0}, step={"x": prev("x") + 1}, output="x", over=1)


def test_scan_repr_over() -> None:
    scan = Scan(init={"x": 0}, step={"x": prev("x") + 1}, output="x", over="node")
    assert "(over): 'node'" in repr(scan)


def test_scan_positions() -> None:
    scan = Scan(init={"x": 0}, step={"x": prev("x") + position("time")}, output="x", warmup=1)
    assert objects_are_equal(
        scan._positions(2, 3, CPU), {"position:time": torch.tensor([[-1, 0, 1], [-1, 0, 1]])}
    )


def test_scan_position_keys() -> None:
    assert walk_scan()._position_keys() == []
