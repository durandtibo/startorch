from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator
from typing_extensions import override

from startorch import ref, shared
from startorch.core import Apply, Constant, Expr, Model, Ref, Shared, Stream, Var
from startorch.core.arithmetic import Pow
from startorch.core.expr import (
    Aligned,
    Context,
    _all_hold,
    _operate,
    as_expr,
    check_in_categories,
    check_sizes,
    check_value,
    make_context,
    make_indices,
    make_tasks,
    mask_name,
    repeat_over_axis,
    run_checked,
    sample_masks,
    split_sizes,
    split_tasks,
    unwrap,
)
from startorch.core.keys import Keys, NoiseRequest
from startorch.laws import Normal, Uniform

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

CPU = torch.device("cpu")


class Wrong(Expr):
    r"""Give values that do not match the description."""

    def __init__(self, value: torch.Tensor) -> None:
        super().__init__()
        self._value = value

    @override
    def infer(self, variables: Mapping[str, Var]) -> Var:
        return Var("float")

    @override
    def compute(
        self,
        values: Mapping[str, torch.Tensor],
        variables: Mapping[str, Var],
        *,
        context: Context,
        stream: Stream,
    ) -> torch.Tensor:
        return self._value


##########################
#     Tests for Expr     #
##########################


def test_expr_inputs_default() -> None:
    assert Constant(1.0).inputs == {}


def test_expr_sample_nested() -> None:
    assert Normal(mean=Uniform(), shape=(3,)).sample(4, rng=1).shape == (4, 3)


def test_expr_sample_same_seed() -> None:
    expr = Normal(mean=Uniform())
    assert objects_are_equal(expr.sample(4, rng=1), expr.sample(4, rng=1))


def test_expr_sample_torch_generator() -> None:
    expr = Uniform()
    assert objects_are_equal(
        expr.sample(4, rng=make_torch_generator(1)), expr.sample(4, rng=make_torch_generator(1))
    )


def test_expr_sample_shared_object_of_variables_is_one_value() -> None:
    noise = Normal()
    model = Model({"a": Uniform(low=noise, high=10.0), "b": noise, "c": noise}, outputs=["b", "c"])
    batch = model.sample(4, rng=1)
    assert torch.equal(batch["b"], batch["c"])


def test_expr_sample_zero_examples() -> None:
    assert Normal(shape=(3,)).sample(0).shape == (0, 3)


def test_expr_sample_reference() -> None:
    with pytest.raises(ValueError, match=r"can only be read in a model"):
        Normal(mean="x").sample(2)


def test_expr_sample_negative_num_examples() -> None:
    with pytest.raises(ValueError, match=r"non-negative"):
        Uniform().sample(-1)


def test_expr_sample_incorrect_kind() -> None:
    with pytest.raises(TypeError, match=r"Wrong has to give values of kind 'float'"):
        Wrong(torch.zeros(2, dtype=torch.long)).sample(2)


def test_expr_sample_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"Wrong has to give values of shape \(3,\)"):
        Wrong(torch.zeros(2)).sample(3)


@pytest.mark.parametrize(
    ("value", "expected"),
    [("x", Ref), (1, Constant), (True, Constant), ([1.0], Constant), (torch.ones(2), Constant)],
)
def test_expr_resolve(value: object, expected: type) -> None:
    assert isinstance(Expr.resolve(value), expected)


def test_expr_resolve_expr() -> None:
    expr = Uniform()
    assert Expr.resolve(expr) is expr


def test_expr_resolve_config() -> None:
    assert repr(Expr.resolve({"_target_": "startorch.core.Ref", "name": "x"})) == "Ref(name='x')"


def test_expr_resolve_incorrect() -> None:
    with pytest.raises(TypeError, match=r"Expr"):
        Expr.resolve(None)


#########################
#     Tests for Ref     #
#########################


def test_ref_name() -> None:
    assert Ref("x").name == "x"


def test_ref_to_config() -> None:
    assert Ref("x").to_config() == {"_target_": "startorch.core.Ref", "name": "x"}


def test_ref_incorrect_name() -> None:
    with pytest.raises(TypeError, match=r"name"):
        Ref(1)


def test_ref_infer() -> None:
    with pytest.raises(ValueError, match=r"'x' can only be read in a model"):
        Ref("x").infer({})


def test_ref_compute() -> None:
    with pytest.raises(ValueError, match=r"'x' can only be read in a model"):
        Ref("x").compute({}, {}, context=Context(1, CPU, Stream(1)), stream=Stream(1))


##############################
#     Tests for Constant     #
##############################


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1.5, torch.tensor([1.5, 1.5])),
        (2, torch.tensor([2, 2])),
        (True, torch.tensor([True, True])),
        (torch.tensor([1, 2]), torch.tensor([[1, 2], [1, 2]])),
    ],
)
def test_constant_sample(value: object, expected: torch.Tensor) -> None:
    assert objects_are_equal(Constant(value).sample(2), expected)


def test_constant_sample_belongs_to_caller() -> None:
    constant = Constant(torch.ones(2))
    constant.sample(1).add_(1.0)
    assert objects_are_equal(constant.sample(1), torch.ones(1, 2))


def test_constant_copies_the_tensor() -> None:
    value = torch.ones(2)
    constant = Constant(value)
    value.add_(1.0)
    assert objects_are_equal(constant.tensor, torch.ones(2))


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1.5, Var("float")),
        (2, Var("int")),
        (True, Var("bool")),
        (torch.ones(2, 3), Var("float", (2, 3))),
    ],
)
def test_constant_infer(value: object, expected: Var) -> None:
    assert Constant(value).infer({}) == expected


def test_constant_repr() -> None:
    assert repr(Constant(2.0)) == "Constant(value=2.0, axes=(), categories=None)"


def test_constant_incorrect_value() -> None:
    with pytest.raises(TypeError, match=r"value"):
        Constant("x")


#############################
#     Tests for as_expr     #
#############################


def test_as_expr() -> None:
    assert repr(as_expr(2.0)) == "Constant(value=2.0, axes=(), categories=None)"


############################
#     Tests for unwrap     #
############################


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (Ref("x"), "x"),
        (Constant(1.0), 1.0),
        ({"a": Ref("x"), "b": Constant(2)}, {"a": "x", "b": 2}),
        ([Ref("x"), 1], ["x", 1]),
        ((Constant(2),), (2,)),
        (3, 3),
    ],
)
def test_unwrap(value: object, expected: object) -> None:
    assert unwrap(value) == expected


##################################
#     Tests for make_context     #
##################################


def test_make_context() -> None:
    assert make_context(2, rng=1, device="cpu").num_examples == 2


def test_make_context_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"num_examples"):
        make_context(2.0, rng=None, device=None)


##############################################
#     Tests for infer_tree and evaluate     #
##############################################


VALUES = torch.tensor([1.0, 2.0])


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (Constant(VALUES) + 1, [2.0, 3.0]),
        (1 + Constant(VALUES), [2.0, 3.0]),
        (Constant(VALUES) - 1, [0.0, 1.0]),
        (1 - Constant(VALUES), [0.0, -1.0]),
        (Constant(VALUES) * 2, [2.0, 4.0]),
        (2 * Constant(VALUES), [2.0, 4.0]),
        (Constant(VALUES) / 2, [0.5, 1.0]),
        (2 / Constant(VALUES), [2.0, 1.0]),
        (Constant(VALUES) ** 2, [1.0, 4.0]),
        (-Constant(VALUES), [-1.0, -2.0]),
        (Constant(VALUES) @ torch.eye(2), [1.0, 2.0]),
        (torch.eye(2) @ Constant(VALUES), [1.0, 2.0]),
        (VALUES + Constant(VALUES), [2.0, 4.0]),
    ],
)
def test_expr_operators(expr: Expr, expected: list[float]) -> None:
    assert objects_are_equal(expr.sample(1), torch.tensor([expected]))


def test_operate() -> None:
    assert _operate("pow", "x", exponent=2).to_config() == Apply(Pow(2), ["x"]).to_config()


def test_expr_sample_time() -> None:
    assert Normal(axes="time").sample(2, sizes={"time": 3}).shape == (2, 3)


def test_expr_sample_static_input_is_repeated_over_time() -> None:
    values = Model({"x": Constant(torch.tensor([1.0, 2.0])) + Uniform(0.0, 0.0, axes="time")})
    assert objects_are_equal(
        values.sample(1, sizes={"time": 2})["x"], torch.tensor([[[1.0, 2.0], [1.0, 2.0]]])
    )


def test_expr_sample_missing_length() -> None:
    with pytest.raises(ValueError, match=r"is required"):
        Normal(axes="time").sample(2)


def test_expr_sample_useless_length() -> None:
    with pytest.raises(ValueError, match=r"`sizes` cannot be given"):
        Normal().sample(2, sizes={"time": 3})


def test_make_context_sizes() -> None:
    assert make_context(2, sizes={"time": 3}, rng=1, device="cpu").sizes == {"time": 3}


def test_make_context_negative_length() -> None:
    with pytest.raises(ValueError, match=r"sizes\['time'\]"):
        make_context(2, sizes={"time": -1}, rng=1, device="cpu")


#################################
#     Tests for check_sizes     #
#################################


@pytest.mark.parametrize(
    ("sizes", "axes"),
    [({}, ()), ({"time": 0}, ("time",)), ({"node": 3}, ("node", "node"))],
)
def test_check_sizes(sizes: dict[str, int], axes: tuple[str, ...]) -> None:
    check_sizes(sizes, axes)


def test_check_sizes_missing() -> None:
    with pytest.raises(ValueError, match=r"size of the axes \['time'\] is required"):
        check_sizes({}, ("time",))


def test_check_sizes_useless() -> None:
    with pytest.raises(ValueError, match=r"`sizes` cannot be given for \['time'\]"):
        check_sizes({"time": 0}, ())


######################################
#     Tests for repeat_over_axis     #
######################################


def test_repeat_over_axis_static_and_temporal() -> None:
    values = {"a": torch.tensor([1, 2]), "b": torch.zeros(2, 3)}
    variables = {"a": Var("int"), "b": Var("float", axes="time")}
    aligned = repeat_over_axis(values, variables, Context(2, CPU, Stream(1), length=3))
    assert objects_are_equal(
        aligned.values, {"a": torch.tensor([[1, 1, 1], [2, 2, 2]]), "b": torch.zeros(2, 3)}
    )


def test_repeat_over_axis_without_length() -> None:
    with pytest.raises(ValueError, match=r"number of steps is required"):
        repeat_over_axis({}, {}, Context(2, CPU, Stream(1)))


def test_aligned_length() -> None:
    assert Aligned({}, 3).length == 3


#############################
#     Tests for Context     #
#############################


def test_context_keys_outside_a_loop_are_new() -> None:
    context = Context(1, CPU, Stream(1))
    assert context.keys(Stream(2)) is not context.keys(Stream(2))


def test_context_keys_in_a_loop_are_kept() -> None:
    context = Context(1, CPU, Stream(1), loop={})
    assert context.keys(Stream(2)) is context.keys(Stream(2))


def test_context_keys_of_the_indices() -> None:
    context = Context(1, CPU, Stream(1), indices=torch.tensor([3]))
    expected = Keys(Stream(2).key(), torch.arange(4)).uniform((4, 2))[3:]
    assert objects_are_equal(context.keys(Stream(2)).uniform((1, 2)), expected)


def test_context_keys_without_indices() -> None:
    context = Context(2, CPU, Stream(1))
    expected = Keys(Stream(2).key(), torch.arange(2)).uniform((2,))
    assert objects_are_equal(context.keys(Stream(2)).uniform((2,)), expected)


##################################
#     Tests for compile_tree     #
##################################


def test_constant_time() -> None:
    assert Constant(1.0, axes="time").sample(2, sizes={"time": 2}).tolist() == [
        [1.0, 1.0],
        [1.0, 1.0],
    ]


def test_constant_incorrect_time() -> None:
    with pytest.raises(TypeError, match=r"time"):
        Constant(1.0, time=1)


def test_constant_categories() -> None:
    assert Constant(1, categories=3).infer({}) == Var("int", categories=3)


def test_constant_categories_repr() -> None:
    assert repr(Constant(1, categories=3)) == "Constant(value=1, axes=(), categories=3)"


@pytest.mark.parametrize("value", [-1, 3, torch.tensor([0, 3])])
def test_constant_not_a_category(value: object) -> None:
    with pytest.raises(ValueError, match=r"have to be categories in \[0, 3\)"):
        Constant(value, categories=3)


def test_constant_categories_of_floats() -> None:
    with pytest.raises(ValueError, match=r"Only integer values have categories"):
        Constant(1.0, categories=3)


def test_constant_categories_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"categories must be an int"):
        Constant(1, categories=1.5)


@pytest.mark.parametrize("constant", [Constant(1, axes="time"), Constant(1, categories=2)])
def test_unwrap_keeps_the_constant(constant: Constant) -> None:
    assert unwrap(constant) is constant


#########################################
#     Tests for check_in_categories     #
#########################################


@pytest.mark.parametrize("values", [[], [0], [0, 2, 2]])
def test_check_in_categories_valid(values: list) -> None:
    check_in_categories(torch.tensor(values, dtype=torch.long), 3)


@pytest.mark.parametrize("values", [[-1], [0, 3]])
def test_check_in_categories_incorrect(values: list) -> None:
    with pytest.raises(ValueError, match=r"have to be categories in \[0, 3\)"):
        check_in_categories(torch.tensor(values), 3)


###############################
#     Tests for operators     #
###############################


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (Ref("x") < 2, [1, 0, 0]),
        (Ref("x") <= 2, [1, 1, 0]),
        (Ref("x") > 2, [0, 0, 1]),
        (Ref("x") >= 2, [0, 1, 1]),
        (int("2") < Ref("x"), [0, 0, 1]),
        (torch.tensor(2) >= Ref("x"), [1, 1, 0]),
        (abs(Ref("x") - 2), [1, 0, 1]),
    ],
)
def test_expr_operator(expr: Expr, expected: list) -> None:
    model = Model({"u": Constant(torch.tensor([1, 2, 3])), "x": Ref("u"), "y": expr})
    assert model.sample(1)["y"][0].tolist() == expected


def test_expr_getitem_indexes_the_event_dimensions() -> None:
    model = Model({"x": Constant(torch.tensor([[1, 2], [3, 4]])), "y": Ref("x")[..., 1]})
    assert model.sample(2)["y"].tolist() == [[2, 4], [2, 4]]


def test_expr_getitem_with_time_axis() -> None:
    model = Model({"x": Constant(torch.tensor([1, 2]), axes="time"), "y": Ref("x")[1]})
    assert model.sample(2, sizes={"time": 3})["y"].tolist() == [[2, 2, 2], [2, 2, 2]]


def test_expr_equality_is_the_one_of_python() -> None:
    assert Ref("x") != Ref("x")


def test_expr_has_no_truth_value() -> None:
    with pytest.raises(TypeError, match=r"no truth value"):
        bool(Ref("x"))


def test_expr_chained_comparison() -> None:
    with pytest.raises(TypeError, match=r"comparisons do not chain"):
        _ = 0 < Ref("x") < 1


def test_expr_is_not_iterable() -> None:
    with pytest.raises(TypeError, match=r"not iterable"):
        iter(Ref("x"))


def test_expr_over_time_is_false() -> None:
    assert Constant(1.0).axis is None


def test_expr_input_length_is_the_one_of_the_values() -> None:
    assert Constant(1.0).input_length is None


def test_expr_sample_shared_object_is_one_value() -> None:
    u = Uniform()
    assert (u - u).sample(4, rng=1).tolist() == [0.0, 0.0, 0.0, 0.0]


def test_expr_sample_two_objects_are_independent() -> None:
    expr = Uniform() - Uniform()
    assert expr.sample(4, rng=1).ne(0).all()


#########################################
#     Tests for sample with indices     #
#########################################


def test_expr_sample_index() -> None:
    assert objects_are_equal(
        Normal().sample(index=range(3, 6), rng=1), Normal().sample(6, rng=1)[3:]
    )


def test_make_context_index() -> None:
    context = make_context(index=[4, 2], rng=1, device="cpu")
    assert objects_are_equal(context.indices, torch.tensor([4, 2]))


def test_make_context_num_examples_indices() -> None:
    assert objects_are_equal(make_context(2, rng=1, device="cpu").indices, torch.tensor([0, 1]))


@pytest.mark.parametrize("kwargs", [{}, {"num_examples": 2, "index": [0, 1]}])
def test_make_context_not_one_of_num_examples_and_index(kwargs: dict) -> None:
    with pytest.raises(ValueError, match=r"Exactly one"):
        make_context(rng=1, device="cpu", **kwargs)


###################################
#     Tests for make_indices     #
###################################


@pytest.mark.parametrize("index", [[1, 2], (1, 2), range(1, 3), torch.tensor([1, 2])])
def test_make_indices(index: object) -> None:
    assert objects_are_equal(make_indices(index, CPU), torch.tensor([1, 2]))


def test_make_indices_empty() -> None:
    assert objects_are_equal(make_indices([], CPU), torch.empty(0, dtype=torch.long))


def test_make_indices_is_a_copy() -> None:
    index = torch.tensor([1])
    make_indices(index, CPU).add_(1)
    assert objects_are_equal(index, torch.tensor([1]))


def test_make_indices_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"index"):
        make_indices(3, CPU)


@pytest.mark.parametrize("index", [[1.5], [True]])
def test_make_indices_not_integers(index: list) -> None:
    with pytest.raises(TypeError, match=r"contain integers"):
        make_indices(index, CPU)


def test_make_indices_incorrect_shape() -> None:
    with pytest.raises(ValueError, match=r"1-dimensional"):
        make_indices(torch.zeros(2, 2, dtype=torch.long), CPU)


def test_make_indices_negative() -> None:
    with pytest.raises(ValueError, match=r"non-negative"):
        make_indices([-1], CPU)


#################################
#     Tests for check_value     #
#################################


def test_check_value_correct() -> None:
    context = make_context(2, sizes={"time": 3}, rng=0, device="cpu")
    var = Var("float", (4,), axes=("time",))
    assert check_value(torch.zeros(2, 3, 4), var, context, Constant(1.0)) is None


def test_check_value_incorrect_kind() -> None:
    context = make_context(2, rng=0, device="cpu")
    with pytest.raises(TypeError, match=r"Constant has to give values of kind 'float'"):
        check_value(torch.zeros(2, dtype=torch.long), Var("float"), context, Constant(1.0))


def test_check_value_incorrect_shape() -> None:
    context = make_context(2, rng=0, device="cpu")
    with pytest.raises(ValueError, match=r"Constant has to give values of shape \(2,\)"):
        check_value(torch.zeros(3), Var("float"), context, Constant(1.0))


##################################
#     Tests for draws, step      #
##################################


def test_expr_draws() -> None:
    assert not Constant(1.0).draws


def test_expr_step() -> None:
    assert Constant(1.0).step == {}


##########################################
#     Tests for the density of Expr      #
##########################################


def test_expr_has_no_density() -> None:
    assert not Constant(1.0).has_density


def test_expr_log_density() -> None:
    assert Constant(1.0).log_density(torch.ones(1), None) is None


def test_constant_keeps_the_graph() -> None:
    theta = torch.ones(2, requires_grad=True)
    Constant(theta).sample(3).sum().backward()
    assert theta.grad.tolist() == [3.0, 3.0]


def test_constant_of_a_tensor_with_gradient_is_a_copy() -> None:
    theta = torch.ones(2, requires_grad=True)
    constant = Constant(theta)
    with torch.no_grad():
        theta.zero_()
    assert constant.sample(1).tolist() == [[1.0, 1.0]]


def test_constant_with_gradient_can_be_deepcopied() -> None:
    constant = Constant(torch.ones(2, requires_grad=True))
    assert copy.deepcopy(constant) is constant


#################################
#     Tests for run_checked     #
#################################


def checked_context() -> Context:
    return Context(1, torch.device("cpu"), Stream(1))


def check(holds: bool) -> Callable[[Context], str]:
    def function(context: Context) -> str:
        if context.checks is None:
            msg = "read at once"
            raise ValueError(msg)
        context.checks.append(torch.tensor(holds))
        return "deferred"

    return function


def test_run_checked_valid() -> None:
    assert run_checked(check(True), checked_context()) == "deferred"


def test_run_checked_invalid() -> None:
    with pytest.raises(ValueError, match=r"read at once"):
        run_checked(check(False), checked_context())


def fail(context: Context) -> None:
    if context.checks is None:
        msg = "read at once"
        raise ValueError(msg)
    context.checks.append(torch.tensor(False))
    msg = "later failure"
    raise RuntimeError(msg)


def test_run_checked_invalid_before_a_failure() -> None:
    with pytest.raises(ValueError, match=r"read at once"):
        run_checked(fail, checked_context())


def test_run_checked_failure_with_valid_checks() -> None:
    def function(context: Context) -> None:
        msg = f"failure with {context.checks}"
        raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match=r"failure with \[\]"):
        run_checked(function, checked_context())


@pytest.mark.parametrize(
    ("checks", "device", "expected"),
    [
        (None, "cpu", True),
        ([], "cpu", True),
        ([torch.tensor(True), torch.tensor(False)], "cpu", False),
        ([torch.tensor(False)], "meta", True),
    ],
)
def test_all_hold(checks: list | None, device: str, expected: bool) -> None:
    context = Context(1, torch.device(device), Stream(1), checks=checks)
    assert _all_hold(context) is expected


def test_context_keys_gets_prefetched_noise() -> None:
    request = NoiseRequest(Stream(1).key(), torch.arange(2), "uniform", 1, torch.float32)
    context = Context(
        2, torch.device("cpu"), Stream(1), noise={Stream(1): (request, torch.zeros(2, 1))}
    )
    assert context.keys(Stream(1)).uniform((2,)).tolist() == [0.0, 0.0]


def test_expr_noise_request() -> None:
    assert Ref("x").noise_request(Var("float"), context=checked_context(), stream=Stream(1)) is None


############################
#     Tests for Shared     #
############################


def test_shared_sample() -> None:
    assert Shared(Normal()).sample(3, rng=1).shape == ()


def test_shared_function() -> None:
    assert isinstance(shared(1.0), Shared)


def test_ref_function() -> None:
    assert ref("x").name == "x"


def test_shared_has_density() -> None:
    assert Shared(Normal()).has_density


def test_shared_log_density() -> None:
    model = Model({"x": Shared(Normal())})
    # log N(0; 0, 1)
    particles = model.condition({"x": 0.0}, num_particles=2, rng=1)
    assert particles.weights.tolist() == [0.5, 0.5]


def test_shared_infer() -> None:
    assert Shared(1.0).infer({"value": Var("float", (2,))}) == Var("float", (2,))


def test_shared_compute() -> None:
    value = torch.ones(2)
    assert Shared(1.0).compute({"value": value}, {}, context=None, stream=None) is value


#################################
#     Tests for split_sizes     #
#################################


def test_split_sizes() -> None:
    assert split_sizes({"time": (2, 5), "node": 3}, ["time", "node"], ["x"]) == (
        {"time": 5, "node": 3},
        {"time": 2},
    )


def test_split_sizes_none() -> None:
    assert split_sizes(None, [], ["x"]) == ({}, {})


@pytest.mark.parametrize("size", [1.5, (1, 1.5), (1.5, 2)])
def test_split_sizes_incorrect_type(size: object) -> None:
    with pytest.raises(TypeError, match=r"sizes\['time'\]"):
        split_sizes({"time": size}, ["time"], ["x"])


@pytest.mark.parametrize("size", [-1, (-1, 5), (6, 5), (1, 2, 3)])
def test_split_sizes_incorrect_value(size: object) -> None:
    with pytest.raises(ValueError, match=r"sizes\['time'\]"):
        split_sizes({"time": size}, ["time"], ["x"])


def test_split_sizes_incorrect_mapping() -> None:
    with pytest.raises(TypeError, match=r"sizes"):
        split_sizes([("time", 2)], ["time"], ["x"])


def test_split_sizes_mask_variable() -> None:
    with pytest.raises(ValueError, match=r"already a variable"):
        split_sizes({"time": (1, 5)}, ["time"], ["x", "time_mask"])


################################
#     Tests for make_tasks     #
################################


@pytest.mark.parametrize(
    ("tasks", "expected"), [(2, [0, 1]), (range(3, 5), [3, 4]), ([5], [5]), (0, [])]
)
def testmake_tasks(tasks: object, expected: list[int]) -> None:
    assert make_tasks(tasks, torch.device("cpu")).tolist() == expected


@pytest.mark.parametrize(
    ("tasks", "error", "match"),
    [
        (-1, ValueError, r"tasks"),
        ([-1], ValueError, r"non-negative|negative"),
        (1.5, TypeError, r"`tasks` has to be an integer"),
    ],
)
def test_make_tasks_invalid(tasks: object, error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        make_tasks(tasks, torch.device("cpu"))


#################################
#     Tests for split_tasks     #
#################################


@pytest.mark.parametrize(("leading", "shape"), [(4, (4,)), ((2, 2), (2, 2))])
def test_split_tasks(leading: int | tuple[int, int], shape: tuple[int, ...]) -> None:
    assert split_tasks(torch.zeros(4), leading).shape == shape


###############################
#     Tests for mask_name     #
###############################


def test_mask_name() -> None:
    assert mask_name("time") == "time_mask"


##################################
#     Tests for sample_masks     #
##################################


def test_sample_masks_shape() -> None:
    context = make_context(4, sizes={"time": 5}, rng=1, device="cpu")
    assert sample_masks({"time": 2}, context)["time"].shape == (4, 5)


def test_sample_masks_minimum() -> None:
    context = make_context(100, sizes={"time": 5}, rng=1, device="cpu")
    assert sample_masks({"time": 2}, context)["time"].sum(dim=1).min().item() == 2


def test_sample_masks_no_axis() -> None:
    assert sample_masks({}, make_context(2, rng=1, device="cpu")) == {}


#################################
#     Tests for Expr.sample     #
#################################


def test_expr_sample_variable_size_padding() -> None:
    value = Normal(axes="time").sample(100, sizes={"time": (0, 3)}, rng=1)
    assert (value == 0).any()


def test_expr_sample_variable_size_as_model() -> None:
    sizes = {"time": (1, 5)}
    assert objects_are_equal(
        Normal(axes="time").sample(4, sizes=sizes, rng=1).shape,
        torch.Size([4, 5]),
    )


def test_expr_sample_incorrect_minimum() -> None:
    with pytest.raises(ValueError, match=r"sizes\['time'\]"):
        Normal(axes="time").sample(1, sizes={"time": (3, 2)}, rng=1)


def test_expr_sample_split() -> None:
    assert not objects_are_equal(
        Normal().sample(3, rng=1, split="train"), Normal().sample(3, rng=1, split="test")
    )


def test_expr_sample_incorrect_split() -> None:
    with pytest.raises(TypeError, match=r"split"):
        Normal().sample(3, rng=1, split=1)


@pytest.mark.parametrize(("tasks", "shape"), [(2, (2, 3)), ([4], (1, 3)), (0, (0, 3))])
def test_expr_sample_tasks(tasks: object, shape: tuple[int, int]) -> None:
    assert Normal().sample(3, rng=1, tasks=tasks).shape == shape


def test_expr_sample_shared_tasks() -> None:
    assert Shared(Normal()).sample(3, rng=1, tasks=2).shape == (2,)


##########################################
#     Tests for Expr.chain_parameters    #
##########################################


def test_expr_is_chain() -> None:
    assert not Constant(1.0).is_chain


def test_expr_chain_parameters_not_a_chain() -> None:
    with pytest.raises(NotImplementedError, match=r"not a Markov chain"):
        Constant(1.0).chain_parameters(None)


def test_expr_has_no_transition() -> None:
    assert not Constant(1.0).has_transition


def test_expr_initial_state_not_a_recurrence() -> None:
    with pytest.raises(NotImplementedError, match=r"not a recurrence"):
        Constant(1.0).initial_state({}, {}, 1)


def test_expr_next_state_not_a_recurrence() -> None:
    with pytest.raises(NotImplementedError, match=r"not a recurrence"):
        Constant(1.0).next_state(torch.zeros(1), {}, {}, context=None, stream=None)


def test_expr_lower() -> None:
    context = Context(2, torch.device("cpu"), Stream(1))
    function = Normal(mean=1.0, std=2.0).lower(
        ("mean", "std"),
        {"mean": Var("float"), "std": Var("float")},
        context=context,
        stream=Stream(1),
    )
    expected = Normal(mean=1.0, std=2.0).compute(
        {"mean": torch.ones(2), "std": torch.full((2,), 2.0)},
        {"mean": Var("float"), "std": Var("float")},
        context=context,
        stream=Stream(1),
    )
    assert objects_are_equal(function(torch.ones(2), torch.full((2,), 2.0)), expected)


def test_expr_batches_steps() -> None:
    assert not Constant(1.0).batches_steps
