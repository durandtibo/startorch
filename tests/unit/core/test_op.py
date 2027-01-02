from __future__ import annotations

import copy
import inspect

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal
from coola.factory.config import OBJECT_TARGET
from typing_extensions import override

from startorch.core import Apply, Component, Expr, FunctionOp, Model, Op, Stream, Var, op
from startorch.core.expr import Context
from startorch.core.op import _find_reference
from startorch.laws import Normal, Uniform
from startorch.ops import Abs, Add, Argmax, Cumsum


def _infer_int(x: Var) -> Var:
    return Var("int", x.shape)


########################
#     Tests for Op     #
########################


class Double(Op):
    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return inputs[0] * 2

    @override
    def infer(self, *variables: Var) -> Var:
        return variables[0]


class Count(Double):
    num_inputs = None


def test_op_apply() -> None:
    assert torch.equal(Double().apply(torch.ones(2)), torch.full((2,), 2.0))


@pytest.mark.parametrize("num_inputs", [0, 2])
def test_op_apply_incorrect_number_of_inputs(num_inputs: int) -> None:
    with pytest.raises(ValueError, match=r"Double takes 1 input"):
        Double().apply(*[torch.ones(1)] * num_inputs)


@pytest.mark.parametrize("num_inputs", [1, 3])
def test_op_check_num_inputs_any(num_inputs: int) -> None:
    Count().check_num_inputs(num_inputs)


def test_op_check_num_inputs_any_zero() -> None:
    with pytest.raises(ValueError, match=r"at least 1 input"):
        Count().check_num_inputs(0)


def test_op_resolve_dict() -> None:
    assert isinstance(Op.resolve({OBJECT_TARGET: "startorch.ops.Abs"}), Abs)


def test_op_resolve_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"Op"):
        Op.resolve({OBJECT_TARGET: "startorch.laws.Uniform"})


def test_op_abstract() -> None:
    with pytest.raises(TypeError, match=r"abstract"):
        Op()


def test_op_call() -> None:
    assert isinstance(Abs()(1.0), Apply)


def test_op_infer_var() -> None:
    assert Abs().infer_var(Var("int", (2,))) == Var("int", (2,))


def test_op_infer_var_min_event_ndim() -> None:
    with pytest.raises(ValueError, match=r"at least 1 event"):
        Argmax().infer_var(Var("float"))


def test_op_compute_batch() -> None:
    assert objects_are_equal(Abs().compute_batch([-torch.ones(2)]), torch.ones(2))


def test_op_min_event_ndim() -> None:
    assert Op.min_event_ndim == 0


###########################
#     Tests for Apply     #
###########################


def test_apply_sample() -> None:
    assert objects_are_equal(Apply(Abs(), [-2.0]).sample(2), torch.tensor([2.0, 2.0]))


def test_apply_inputs() -> None:
    assert list(Apply(Add(), ["a", "b"]).inputs) == ["0", "1"]


def test_apply_infer() -> None:
    assert Apply(Abs(), ["a"]).infer({"0": Var("float", (3,))}) == Var("float", (3,))


def test_apply_configuration() -> None:
    expr = Abs()(Normal())
    resolved = Apply.resolve(expr.to_config())
    assert objects_are_equal(resolved.sample(10, rng=1), expr.sample(10, rng=1))


def test_apply_repr() -> None:
    assert repr(Apply(Abs(), ["a"])) == ("Apply(\n  (op): Abs()\n  (inputs): ['a']\n)")


def test_apply_incorrect_inputs() -> None:
    with pytest.raises(TypeError, match=r"inputs"):
        Apply(Abs(), 1.0)


def test_apply_incorrect_number_of_inputs() -> None:
    with pytest.raises(ValueError, match=r"Abs takes 1 input"):
        Apply(Abs(), [1.0, 2.0])


def test_op_over_time() -> None:
    assert Abs().axis is None


def test_op_takes_mask() -> None:
    assert not Op.takes_mask


def test_apply_over_time_needs_time() -> None:
    expr = Apply(Cumsum(), ["x"])
    with pytest.raises(ValueError, match=r"Cumsum needs a 'time' axis"):
        expr.infer({"0": Var("float", (3,))})


def test_apply_compute_over_time_op_keeps_the_time_axis() -> None:
    context = Context(1, torch.device("cpu"), Stream(1), length=3)
    value = Apply(Cumsum(), ["x"]).compute(
        {"0": torch.ones(1, 3)}, {"0": Var("float", axes="time")}, context=context, stream=Stream(1)
    )
    assert objects_are_equal(value, torch.tensor([[1.0, 2.0, 3.0]]))


@pytest.mark.parametrize(("op", "expected"), [(Cumsum(), True), (Abs(), False)])
def test_apply_over_time(op: Op, expected: bool) -> None:
    assert Apply(op, ["x"]).axis == ("time" if expected else None)


def test_op_invert_default() -> None:
    assert Abs().invert(torch.tensor([1.0]), [None]) is None


def test_apply_op() -> None:
    op = Abs()
    assert Apply(op, ["x"]).op is op


def test_op_split_default() -> None:
    assert Abs().split(torch.tensor([1.0]), [()]) is None


@pytest.mark.parametrize(("expr", "expected"), [(2.0 * Uniform(), True), (abs(Uniform()), False)])
def test_apply_has_density(expr: Expr, expected: bool) -> None:
    assert expr.has_density is expected


################################
#     Tests for FunctionOp     #
################################


def same(x: Var, **params: object) -> Var:
    del params  # the output does not depend on them
    return Var(x.kind, x.shape)


@op(infer=same)
def scale(x: torch.Tensor, *, factor: float = 2.0) -> torch.Tensor:
    return x * factor


def test_function_op_apply() -> None:
    assert objects_are_equal(scale.apply(torch.tensor([1.0])), torch.tensor([2.0]))


def test_function_op_params() -> None:
    assert objects_are_equal(scale(1.0, factor=3.0).sample(2), torch.tensor([3.0, 3.0]))


def test_function_op_params_do_not_change_the_operation() -> None:
    scale(1.0, factor=3.0)
    assert objects_are_equal(scale.apply(torch.tensor([1.0])), torch.tensor([2.0]))


def test_function_op_axis() -> None:
    assert FunctionOp(torch.abs, same, axis="time").axis == "time"


def test_function_op_config() -> None:
    assert scale.to_config() == {
        "_target_": "startorch.core.FunctionOp",
        "function": f"{__name__}.scale",
        "infer": f"{__name__}.same",
        "axis": None,
        "params": {},
    }


def test_function_op_resolve() -> None:
    expr = scale(1.0, factor=3.0)
    assert objects_are_equal(
        Component.resolve(expr.to_config()).sample(2), torch.tensor([3.0, 3.0])
    )


def test_function_op_lambda_config() -> None:
    with pytest.raises(ValueError, match=r"cannot be imported"):
        FunctionOp(lambda x: x, same).to_config()


def test_function_op_unknown_path() -> None:
    with pytest.raises(ValueError, match=r"cannot be imported"):
        FunctionOp("startorch.nope", same)


def test_function_op_not_callable() -> None:
    with pytest.raises(TypeError, match=r"infer"):
        FunctionOp(torch.abs, 1)


def test_function_op_incorrect_params() -> None:
    with pytest.raises(TypeError, match=r"params"):
        FunctionOp(torch.abs, same, params=[1])


def test_function_op_apply_params() -> None:
    made = FunctionOp(torch.add, lambda *_: Var("int"), params={"alpha": 2})
    assert made.apply(torch.tensor(1), torch.tensor(1), alpha=3).item() == 4


def test_function_op_apply_keeps_params() -> None:
    made = FunctionOp(torch.add, lambda *_: Var("int"), params={"alpha": 2})
    assert made.apply(torch.tensor(1), torch.tensor(1)).item() == 3


def test_op_wraps_the_function() -> None:
    def double(x: torch.Tensor) -> torch.Tensor:
        return x * 2

    assert inspect.unwrap(op(infer=_infer_int)(double)) is double


def test_function_op_copy_decorated() -> None:
    made = copy.deepcopy(_triple)
    assert made.apply(torch.tensor(1)).item() == 3


def test_function_op_copy_keeps_the_wrapped_function() -> None:
    made = copy.deepcopy(_triple)
    assert inspect.unwrap(made) is inspect.unwrap(_triple)


def test_function_op_copy_params() -> None:
    made = FunctionOp(torch.add, _infer_int, params={"alpha": 2})
    loaded = copy.deepcopy(made)
    assert loaded.apply(torch.tensor(1), torch.tensor(1)).item() == 3


@op(infer=_infer_int)
def _triple(x: torch.Tensor) -> torch.Tensor:
    return x * 3


def test_find_reference_decorated() -> None:
    assert _find_reference(inspect.unwrap(_triple)) == f"{__name__}._triple"


def test_find_reference_function() -> None:
    assert _find_reference(torch.add) is torch.add


def test_function_op_forward() -> None:
    assert FunctionOp(torch.add, _infer_int, params={"alpha": 2}).forward(
        torch.tensor(1), torch.tensor(1)
    ) == torch.tensor(3)


def test_function_op_call_without_params() -> None:
    made = FunctionOp(torch.add, _infer_int)
    assert made(1, 2).op is made


@pytest.mark.parametrize(
    ("expr", "value", "expected"),
    [
        # log N(0; 0, 1) - log 2, for 2 steps of 3 values
        (Normal(shape=(3,), axes="time") * 2.0, 0.0, -9.6725),
        # log N(0; 0, 1), for 2 steps of 3 values
        (Normal(shape=(3,), axes="time") + 1.0, 1.0, -5.5136),
    ],
)
def test_apply_log_density_axes_and_event(expr: Expr, value: float, expected: float) -> None:
    density = Model({"x": expr}).log_prob({"x": torch.full((1, 2, 3), value)})
    assert objects_are_allclose(density, torch.tensor([expected]), atol=1e-3)


@pytest.mark.parametrize("expr", [Abs()(Normal()), Cumsum()(Normal(axes="time"))])
def test_apply_lower(expr: Apply) -> None:
    context = Context(1, torch.device("cpu"), Stream(1), length=2)
    var = Var("float", axes=("time",) if expr.op.axis else ())
    function = expr.lower(("0",), {"0": var}, context=context, stream=Stream(1))
    value = -torch.ones(1, 2)
    expected = expr.compute({"0": value}, {"0": var}, context=context, stream=Stream(1))
    assert objects_are_equal(function(value), expected)


@pytest.mark.parametrize(
    ("expr", "expected"), [(Abs()(Normal()), True), (Cumsum()(Normal(axes="time")), False)]
)
def test_apply_batches_steps(expr: Apply, expected: bool) -> None:
    assert expr.batches_steps is expected
