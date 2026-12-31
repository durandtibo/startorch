from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal
from coola.factory.config import OBJECT_TARGET
from typing_extensions import override

from startorch.core import Apply, Field, Model, Op, Stream, Var
from startorch.core.expr import Context
from startorch.laws import Normal
from startorch.op import Abs, Add, Argmax, Cumsum, MissingValues

########################
#     Tests for Op     #
########################


class Double(Op):
    def _apply(self, *inputs: torch.Tensor, **kwargs: object) -> torch.Tensor:
        return inputs[0] * kwargs.get("factor", 2)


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
    assert isinstance(Op.resolve({OBJECT_TARGET: "startorch.op.Abs"}), Abs)


def test_op_resolve_incorrect_type() -> None:
    with pytest.raises(TypeError, match=r"Op"):
        Op.resolve({OBJECT_TARGET: "startorch.tensor.Uniform"})


def test_op_abstract() -> None:
    with pytest.raises(TypeError, match=r"abstract"):
        Op()


def test_op_infer_default_is_unknown() -> None:
    assert Double().infer(Field("float", (2,))) == Field()


def test_op_infer_incorrect_number_of_inputs() -> None:
    with pytest.raises(ValueError, match=r"takes 1 input"):
        Double().infer(Field(), Field())


class Unknown(Op):
    r"""Do not describe the output."""

    @override
    def _apply(self, *inputs: torch.Tensor, stream: Stream) -> torch.Tensor:
        return inputs[0]


def test_op_call() -> None:
    assert isinstance(Abs()(1.0), Apply)


def test_op_call_several_outputs() -> None:
    assert len(MissingValues(0.5)(1.0)) == 2


def test_op_call_key_with_one_output() -> None:
    with pytest.raises(ValueError, match=r"several outputs"):
        Abs()(1.0, key="k")


def test_op_infer_var() -> None:
    assert Abs().infer_var(Var("int", (2,))) == Var("int", (2,))


def test_op_infer_var_several_outputs() -> None:
    expected = (Var("float", (2,)), Var("bool", (2,)))
    assert MissingValues(0.5).infer_var(Var("float", (2,))) == expected


def test_op_infer_var_categories_of_integers_only() -> None:
    assert Argmax().infer_var(Var("float", (4,))) == Var("int", (1,), categories=4)


def test_op_infer_var_min_event_ndim() -> None:
    with pytest.raises(ValueError, match=r"at least 1 event"):
        Argmax().infer_var(Var("float"))


def test_op_infer_var_unknown_output() -> None:
    with pytest.raises(ValueError, match=r"does not describe its output"):
        Unknown().infer_var(Var("float"))


def test_op_infer_categories() -> None:
    assert Abs().infer_categories(Var("float")) is None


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


def test_apply_infer_output() -> None:
    expr = Apply(MissingValues(0.5), ["a"], output=1)
    assert expr.infer({"0": Var("float", (3,))}) == Var("bool", (3,))


def test_apply_one_output_has_no_stream_key() -> None:
    assert Apply(Abs(), ["a"]).stream_key is None


def test_apply_stream_key() -> None:
    assert Apply(MissingValues(0.5), ["a"], output=0, key="k").stream_key == "k"


def test_apply_default_stream_key_is_the_same_for_all_outputs() -> None:
    first, second = MissingValues(0.5)("a")
    assert first.stream_key == second.stream_key


def test_apply_outputs_are_consistent_with_random_inputs() -> None:
    values, missing = MissingValues(0.5)(Normal())
    model = Model({"x": values, "y": missing})
    batch = model.sample(100, rng=1)
    assert objects_are_equal(batch["x"].isnan(), batch["y"])


def test_apply_different_keys_give_different_values() -> None:
    op = MissingValues(0.5)
    model = Model({"a": op(1.0, key="a")[1], "b": op(1.0, key="b")[1]})
    batch = model.sample(100, rng=1)
    assert not torch.equal(batch["a"], batch["b"])


def test_apply_configuration() -> None:
    expr = MissingValues(0.5)(Normal())[1]
    resolved = Apply.resolve(expr.to_config())
    assert objects_are_equal(resolved.sample(10, rng=1), expr.sample(10, rng=1))


def test_apply_repr() -> None:
    assert repr(Apply(Abs(), ["a"])) == (
        "Apply(\n  (op): Abs()\n  (inputs): ['a']\n  (output): None\n  (key): None\n)"
    )


def test_apply_incorrect_inputs() -> None:
    with pytest.raises(TypeError, match=r"inputs"):
        Apply(Abs(), 1.0)


def test_apply_incorrect_number_of_inputs() -> None:
    with pytest.raises(ValueError, match=r"Abs takes 1 input"):
        Apply(Abs(), [1.0, 2.0])


@pytest.mark.parametrize("kwargs", [{"output": 0}, {"key": "k"}])
def test_apply_output_or_key_with_one_output(kwargs: dict) -> None:
    with pytest.raises(ValueError, match=r"operations with several outputs"):
        Apply(Abs(), [1.0], **kwargs)


def test_apply_missing_output() -> None:
    with pytest.raises(TypeError, match=r"output"):
        Apply(MissingValues(0.5), [1.0])


def test_apply_output_out_of_range() -> None:
    with pytest.raises(ValueError, match=r"output"):
        Apply(MissingValues(0.5), [1.0], output=2)


def test_apply_incorrect_key() -> None:
    with pytest.raises(TypeError, match=r"key"):
        Apply(MissingValues(0.5), [1.0], output=0, key=1)


def test_op_over_time() -> None:
    assert not Abs().over_time


def test_op_takes_mask() -> None:
    assert not Op.takes_mask


def test_apply_compute_over_time_keeps_the_time_axis() -> None:
    context = Context(1, torch.device("cpu"), Stream(1), length=3)
    value = Apply(Cumsum(), ["x"]).compute_over_time(
        {"0": torch.ones(1, 3)}, {"0": Var("float", time=True)}, context=context, stream=Stream(1)
    )
    assert objects_are_equal(value, torch.tensor([[1.0, 2.0, 3.0]]))


@pytest.mark.parametrize(
    "expr", [Apply(Abs(), ["x"]), Apply(MissingValues(0.0), ["x"], output=1)], ids=["one", "two"]
)
def test_apply_prepare(expr: Apply) -> None:
    context = Context(2, torch.device("cpu"), Stream(1))
    function = expr.prepare({"0": Var("float")}, context=context, stream=Stream(1))
    assert objects_are_equal(
        function({"0": torch.zeros(2)}),
        expr.compute({"0": torch.zeros(2)}, {}, context=context, stream=Stream(1)),
    )


def test_apply_over_time_needs_time() -> None:
    expr = Apply(Cumsum(), ["x"])
    with pytest.raises(ValueError, match=r"Cumsum needs a time axis"):
        expr.infer({"0": Var("float", (3,))})
