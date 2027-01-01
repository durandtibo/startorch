from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from coola.equality import objects_are_equal
from coola.random import make_torch_generator
from typing_extensions import override

from startorch.core import Apply, Constant, Expr, Model, Ref, Stream, Var
from startorch.core.arithmetic import Pow
from startorch.core.expr import (
    Aligned,
    Context,
    _operate,
    as_expr,
    check_in_categories,
    check_length,
    compile_tree,
    evaluate,
    infer_tree,
    make_context,
    repeat_over_time,
    unwrap,
)
from startorch.laws import Normal, Uniform

if TYPE_CHECKING:
    from collections.abc import Mapping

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


def test_expr_sample_shared_object_is_independent() -> None:
    noise = Normal()
    model = Model({"a": Uniform(low=noise, high=10.0), "b": noise, "c": noise}, outputs=["b", "c"])
    batch = model.sample(4, rng=1)
    assert not torch.equal(batch["b"], batch["c"])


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
    assert repr(Constant(2.0)) == "Constant(value=2.0, time=False, categories=None)"


def test_constant_incorrect_value() -> None:
    with pytest.raises(TypeError, match=r"value"):
        Constant("x")


#############################
#     Tests for as_expr     #
#############################


def test_as_expr() -> None:
    assert repr(as_expr(2.0)) == "Constant(value=2.0, time=False, categories=None)"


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
    assert make_context(2, rng=1, device="cpu") == Context(2, CPU, Stream(1))


def test_make_context_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"num_examples"):
        make_context(2.0, rng=None, device=None)


##############################################
#     Tests for infer_tree and evaluate     #
##############################################


def test_infer_tree() -> None:
    expr = Normal(mean="x")
    found = infer_tree(expr, {"x": Var("float", (2,))})
    assert found[id(expr)] == Var("float", (2,))


def test_evaluate_reference() -> None:
    expr = Ref("x")
    env = {"x": torch.ones(2)}
    value, var = evaluate(
        expr, env, {id(expr): Var("float")}, context=Context(2, CPU, Stream(1)), stream=Stream(1)
    )
    assert value is env["x"]
    assert var == Var("float")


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


def test_expr_stream_key() -> None:
    assert Constant(1.0).stream_key is None


def test_operate() -> None:
    assert _operate("pow", "x", exponent=2).to_config() == Apply(Pow(2), ["x"]).to_config()


def test_expr_sample_time() -> None:
    assert Normal(time=True).sample(2, length=3).shape == (2, 3)


def test_expr_sample_static_input_is_repeated_over_time() -> None:
    values = Model({"x": Constant(torch.tensor([1.0, 2.0])) + Uniform(0.0, 0.0, time=True)})
    assert objects_are_equal(
        values.sample(1, length=2)["x"], torch.tensor([[[1.0, 2.0], [1.0, 2.0]]])
    )


def test_expr_sample_missing_length() -> None:
    with pytest.raises(ValueError, match=r"`length` is required"):
        Normal(time=True).sample(2)


def test_expr_sample_useless_length() -> None:
    with pytest.raises(ValueError, match=r"`length` cannot be given"):
        Normal().sample(2, length=3)


def test_make_context_length() -> None:
    assert make_context(2, length=3, rng=1, device="cpu").length == 3


def test_make_context_negative_length() -> None:
    with pytest.raises(ValueError, match=r"length"):
        make_context(2, length=-1, rng=1, device="cpu")


def test_infer_tree_time() -> None:
    expr = Constant(1.0) + Normal(time=True)
    assert infer_tree(expr, {})[id(expr)] == Var("float", time=True)


##################################
#     Tests for check_length     #
##################################


@pytest.mark.parametrize(("length", "time"), [(None, False), (0, True), (3, True)])
def test_check_length(length: int | None, time: bool) -> None:
    check_length(length, time)


def test_check_length_missing() -> None:
    with pytest.raises(ValueError, match=r"`length` is required"):
        check_length(None, time=True)


def test_check_length_useless() -> None:
    with pytest.raises(ValueError, match=r"`length` cannot be given"):
        check_length(0, time=False)


######################################
#     Tests for repeat_over_time     #
######################################


def test_repeat_over_time_static_and_temporal() -> None:
    values = {"a": torch.tensor([1, 2]), "b": torch.zeros(2, 3)}
    variables = {"a": Var("int"), "b": Var("float", time=True)}
    aligned = repeat_over_time(values, variables, Context(2, CPU, Stream(1), length=3))
    assert objects_are_equal(
        aligned.values, {"a": torch.tensor([[1, 1, 1], [2, 2, 2]]), "b": torch.zeros(2, 3)}
    )


def test_repeat_over_time_without_length() -> None:
    with pytest.raises(ValueError, match=r"`length` is required"):
        repeat_over_time({}, {}, Context(2, CPU, Stream(1)))


def test_aligned_length() -> None:
    assert Aligned({}, 3).length == 3


def test_expr_compute_over_time() -> None:
    value = Constant(2.0).compute_over_time(
        {}, {}, context=Context(2, CPU, Stream(1), length=3), stream=Stream(1)
    )
    assert objects_are_equal(value, torch.full((2, 3), 2.0))


def test_expr_prepare() -> None:
    function = Constant(2.0).prepare({}, context=Context(2, CPU, Stream(1)), stream=Stream(1))
    assert objects_are_equal(function({}), torch.full((2,), 2.0))


#############################
#     Tests for Context     #
#############################


def test_context_rng_outside_a_loop() -> None:
    assert Context(1, CPU, Stream(1)).rng(Stream(2)) == Stream(2)


def test_context_rng_in_a_loop_keeps_the_generator() -> None:
    context = Context(1, CPU, Stream(1), generators={})
    assert context.rng(Stream(2)) is context.rng(Stream(2))


def test_context_generator() -> None:
    generator = Context(1, CPU, Stream(1)).generator(Stream(2))
    assert generator.initial_seed() == Stream(2).torch(CPU).initial_seed()


def test_context_generator_in_a_loop() -> None:
    context = Context(1, CPU, Stream(1), generators={})
    assert context.generator(Stream(2)) is context.generator(Stream(2))


##################################
#     Tests for compile_tree     #
##################################


def test_compile_tree_value() -> None:
    expr = Ref("x") * 2 + 1
    function = compile_tree(
        expr,
        infer_tree(expr, {"x": Var("float")}),
        context=Context(1, CPU, Stream(1)),
        stream=Stream(1),
    )
    assert objects_are_equal(function({"x": torch.tensor([3.0])}), torch.tensor([7.0]))


def test_compile_tree_draws_new_values_in_a_loop() -> None:
    expr = Normal()
    function = compile_tree(
        expr,
        infer_tree(expr, {}),
        context=Context(4, CPU, Stream(1), generators={}),
        stream=Stream(1),
    )
    assert not torch.equal(function({}), function({}))


def test_expr_input_context_is_the_context() -> None:
    context = make_context(2, length=3, rng=1, device="cpu")
    assert Constant(torch.tensor(1.0)).input_context(context) is context


def test_constant_time() -> None:
    assert Constant(1.0, time=True).sample(2, length=2).tolist() == [[1.0, 1.0], [1.0, 1.0]]


def test_constant_incorrect_time() -> None:
    with pytest.raises(TypeError, match=r"time"):
        Constant(1.0, time=1)


def test_constant_categories() -> None:
    assert Constant(1, categories=3).infer({}) == Var("int", categories=3)


def test_constant_categories_repr() -> None:
    assert repr(Constant(1, categories=3)) == "Constant(value=1, time=False, categories=3)"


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


@pytest.mark.parametrize("constant", [Constant(1, time=True), Constant(1, categories=2)])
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
    model = Model({"x": Constant(torch.tensor([1, 2]), time=True), "y": Ref("x")[1]})
    assert model.sample(2, length=3)["y"].tolist() == [[2, 2, 2], [2, 2, 2]]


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
