from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Model, Ref, Stream, Var
from startorch.core.expr import Context, unwrap
from startorch.corruptions import outliers
from startorch.laws import Normal, Poisson, Uniform
from startorch.ops import Argmax
from startorch.processes import Lags, Prev, Scan, lags, prev
from startorch.processes.scan import _broadcasts_to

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
