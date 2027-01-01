from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_allclose, objects_are_equal

from startorch.core import Constant, Model, Op, Var
from startorch.core.arithmetic import (
    Abs,
    Add,
    Div,
    Index,
    Less,
    LessEqual,
    MatMul,
    Mul,
    Neg,
    Pow,
    Sub,
    _check_not_bool,
    _decode_index,
    _encode_index,
)
from startorch.core.expr import OPERATORS

#################################
#     Tests for BroadcastOp     #
#################################


def test_broadcast_op_infer_var_broadcasts_the_shapes() -> None:
    assert Add().infer_var(Var("int", (3,)), Var("float", (2, 1))) == Var("float", (2, 3))


def test_broadcast_op_infer_var_incompatible_shapes() -> None:
    with pytest.raises(ValueError, match=r"cannot be broadcast"):
        Add().infer_var(Var("float", (3,)), Var("float", (2,)))


def test_broadcast_op_compute_batch_aligns_the_examples() -> None:
    out = Add().compute_batch([torch.tensor([1.0, 2.0]), torch.zeros(2, 3)])
    assert objects_are_equal(out, torch.tensor([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]))


#########################
#     Tests for Add     #
#########################


@pytest.mark.parametrize(
    ("values", "expected"), [([7.0], 7.0), ([7.0, 2.0], 9.0), ([7.0, 2.0, 1.0], 10.0)]
)
def test_add_apply(values: list[float], expected: float) -> None:
    inputs = [torch.tensor([value]) for value in values]
    assert objects_are_equal(Add().apply(*inputs), torch.tensor([expected]))


def test_add_apply_one_input_returns_a_copy() -> None:
    values = torch.ones(2)
    Add().apply(values).add_(1)
    assert objects_are_equal(values, torch.ones(2))


def test_add_apply_no_input() -> None:
    with pytest.raises(ValueError, match=r"Add takes at least 1 input"):
        Add().apply()


#########################
#     Tests for Mul     #
#########################


@pytest.mark.parametrize(
    ("values", "expected"), [([7.0], 7.0), ([7.0, 2.0], 14.0), ([7.0, 2.0, 3.0], 42.0)]
)
def test_mul_apply(values: list[float], expected: float) -> None:
    inputs = [torch.tensor([value]) for value in values]
    assert objects_are_equal(Mul().apply(*inputs), torch.tensor([expected]))


def test_mul_apply_one_input_returns_a_copy() -> None:
    values = torch.ones(2)
    Mul().apply(values).add_(1)
    assert objects_are_equal(values, torch.ones(2))


#################################
#     Tests for Sub and Div     #
#################################


@pytest.mark.parametrize(("op", "expected"), [(Sub(), 5.0), (Div(), 3.5)], ids=["sub", "div"])
def test_binary_apply(op: Op, expected: float) -> None:
    out = op.apply(torch.tensor([7.0]), torch.tensor([2.0]))
    assert objects_are_equal(out, torch.tensor([expected]))


@pytest.mark.parametrize("op", [Sub(), Div()], ids=["sub", "div"])
def test_binary_apply_one_input(op: Op) -> None:
    with pytest.raises(ValueError, match=r"takes 2 input"):
        op.apply(torch.ones(1))


@pytest.mark.parametrize(("rounding_mode", "expected"), [("floor", -4.0), ("trunc", -3.0)])
def test_div_apply_rounding_mode(rounding_mode: str, expected: float) -> None:
    out = Div(rounding_mode=rounding_mode).apply(torch.tensor([-7.0]), torch.tensor([2.0]))
    assert objects_are_equal(out, torch.tensor([expected]))


def test_div_incorrect_rounding_mode() -> None:
    with pytest.raises(ValueError, match=r"rounding_mode"):
        Div(rounding_mode="nope")


@pytest.mark.parametrize(
    ("op", "kind"),
    [(Add(), "int"), (Mul(), "int"), (Sub(), "int"), (Div(), "float")],
    ids=["add", "mul", "sub", "div"],
)
def test_binary_infer(op: Op, kind: str) -> None:
    fields = [Var("int", (3,))] * 2
    assert op.infer(*fields) == Var(kind, (3,))


def test_div_infer_rounding_mode() -> None:
    fields = [Var("int", (3,))] * 2
    assert Div(rounding_mode="floor").infer(*fields) == Var("int", (3,))


#########################
#     Tests for Pow     #
#########################


def test_pow_apply() -> None:
    out = Pow(2).apply(torch.tensor([1.0, -3.0]))
    assert objects_are_equal(out, torch.tensor([1.0, 9.0]))


@pytest.mark.parametrize(("exponent", "kind"), [(2, "int"), (0.5, "float")])
def test_pow_infer(exponent: float, kind: str) -> None:
    assert Pow(exponent).infer(Var("int", (3,))) == Var(kind, (3,))


@pytest.mark.parametrize("exponent", [float("inf"), float("nan")])
def test_pow_not_finite_exponent(exponent: float) -> None:
    with pytest.raises(ValueError, match=r"exponent"):
        Pow(exponent)


#########################
#     Tests for Neg     #
#########################


def test_neg_apply() -> None:
    assert objects_are_equal(Neg().apply(torch.tensor([-2, 1])), torch.tensor([2, -1]))


def test_neg_infer() -> None:
    assert Neg().infer(Var("int", (3,))) == Var("int", (3,))


############################
#     Tests for MatMul     #
############################


@pytest.mark.parametrize(
    ("left", "right", "shape"),
    [
        ((2,), (2,), ()),
        ((2,), (2, 3), (3,)),
        ((3, 2), (2,), (3,)),
        ((3, 2), (2, 4), (3, 4)),
        ((5, 3, 2), (2, 4), (5, 3, 4)),
        ((3, 2), (5, 2, 4), (5, 3, 4)),
    ],
)
def test_mat_mul_shape(
    left: tuple[int, ...], right: tuple[int, ...], shape: tuple[int, ...]
) -> None:
    expr = MatMul()(torch.ones(left), torch.ones(right))
    assert Model({"x": expr}).sample(7)["x"].shape == (7, *shape)


def test_mat_mul_compute_batch_vector_matrix() -> None:
    left = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    right = torch.eye(2).expand(2, 2, 2)
    assert objects_are_equal(MatMul().compute_batch([left, right]), left)


@pytest.mark.parametrize(
    ("kinds", "kind"),
    [(("int", "float"), "float"), (("int", "bool"), "int")],
)
def test_mat_mul_infer_var_kind(kinds: tuple, kind: str) -> None:
    assert MatMul().infer_var(*(Var(item, (2,)) for item in kinds)) == Var(kind)


def test_mat_mul_scalar_input() -> None:
    with pytest.raises(ValueError, match=r"needs event dimensions"):
        MatMul().infer_var(Var("float"), Var("float", (2,)))


def test_mat_mul_incompatible_shapes() -> None:
    with pytest.raises(ValueError, match=r"cannot be multiplied"):
        MatMul().infer_var(Var("float", (3,)), Var("float", (2,)))


def test_mat_mul_apply() -> None:
    assert objects_are_equal(MatMul().apply(torch.ones(2), torch.ones(2)), torch.tensor(2.0))


def test_mat_mul_constant_vectors() -> None:
    expr = MatMul()(Constant(torch.tensor([1.0, 2.0])), Constant(torch.tensor([3.0, 4.0])))
    assert objects_are_equal(expr.sample(2), torch.tensor([11.0, 11.0]))


def test_operators_are_registered() -> None:
    assert {
        "abs": Abs,
        "getitem": Index,
        "le": LessEqual,
        "lt": Less,
        "add": Add,
        "sub": Sub,
        "mul": Mul,
        "truediv": Div,
        "matmul": MatMul,
        "pow": Pow,
        "neg": Neg,
    } == OPERATORS


@pytest.mark.parametrize(
    ("operation", "num_inputs"),
    [(Sub(), 2), (Div(rounding_mode="floor"), 2), (Pow(2), 1), (Neg(), 1)],
)
def test_arithmetic_infer_bool(operation: Op, num_inputs: int) -> None:
    with pytest.raises(TypeError, match=r"does not support values of kind 'bool'"):
        operation.infer(*[Var("bool")] * num_inputs)


def test_sub_infer_one_bool_input() -> None:
    with pytest.raises(TypeError, match=r"Sub does not support values of kind 'bool'"):
        Sub().infer(Var("float"), Var("bool"))


def test_matmul_infer_bool() -> None:
    with pytest.raises(TypeError, match=r"MatMul does not support values of kind 'bool'"):
        MatMul().infer(Var("bool", (2,)), Var("bool", (2,)))


def test_pow_infer_negative_integer_exponent() -> None:
    with pytest.raises(ValueError, match=r"negative integer power \(-1\)"):
        Pow(-1).infer(Var("int"))


def test_pow_infer_negative_integer_exponent_of_floats() -> None:
    assert Pow(-1).infer(Var("float")) == Var("float")


def test_matmul_compute_batch_promotes_the_dtypes() -> None:
    out = MatMul().compute_batch([torch.tensor([[1, 2]]), torch.tensor([[0.5, 1.0]])])
    assert objects_are_equal(out, torch.tensor([2.5]))


#########################
#     Tests for Abs     #
#########################


def test_abs() -> None:
    assert Abs().apply(torch.tensor([-2.0, 0.0, 1.0])).tolist() == [2.0, 0.0, 1.0]


def test_abs_does_not_change_input() -> None:
    values = torch.tensor([-1.0])
    Abs().apply(values)
    assert values.tolist() == [-1.0]


def test_abs_infer_keeps_the_kind() -> None:
    assert Abs().infer(Var("int", (3,))) == Var("int", (3,))


def test_abs_infer_bool() -> None:
    with pytest.raises(TypeError, match=r"Abs does not support values of kind 'bool'"):
        Abs().infer(Var("bool"))


##########################
#     Tests for Less     #
##########################


def test_less() -> None:
    assert Less().apply(torch.tensor([1, 2, 3]), torch.tensor([2, 2, 2])).tolist() == [1, 0, 0]


def test_less_infer() -> None:
    assert Less().infer_var(Var("float", (2, 1)), Var("float", (3,))) == Var(
        "int", (2, 3), categories=2
    )


###############################
#     Tests for LessEqual     #
###############################


def test_less_equal() -> None:
    assert LessEqual().apply(torch.tensor([1, 2, 3]), torch.tensor([2, 2, 2])).tolist() == [1, 1, 0]


def test_less_equal_infer() -> None:
    assert LessEqual().infer_var(Var("float", (2, 1)), Var("float", (3,))) == Var(
        "int", (2, 3), categories=2
    )


###########################
#     Tests for Index     #
###########################


@pytest.mark.parametrize(
    ("index", "expected"),
    [
        (1, [4, 5, 6]),
        (-1, [4, 5, 6]),
        (slice(0, 1), [[1, 2, 3]]),
        ([..., 0], [1, 4]),
        ([1, 2], 6),
        ((0, slice(None, None, 2)), [1, 3]),
        ("1:", [[4, 5, 6]]),
        ([":", "1:3"], [[2, 3], [5, 6]]),
    ],
)
def test_index(index: object, expected: object) -> None:
    assert Index(index).apply(torch.tensor([[1, 2, 3], [4, 5, 6]])).tolist() == expected


def test_index_returns_a_copy() -> None:
    values = torch.tensor([1, 2])
    Index(slice(None)).apply(values).add_(1)
    assert values.tolist() == [1, 2]


def test_index_compute_batch_keeps_the_examples() -> None:
    out = Index(0).compute_batch([torch.tensor([[1, 2], [3, 4], [5, 6]])])
    assert out.tolist() == [1, 3, 5]


def test_index_infer_keeps_the_kind_and_the_categories() -> None:
    var = Var("int", (3, 4), categories=5)
    assert Index([1, "::2"]).infer(var) == Var("int", (2,), categories=5)


@pytest.mark.parametrize("index", [3, -4, [0, 0]])
def test_index_infer_does_not_fit(index: object) -> None:
    with pytest.raises(ValueError, match=r"does not fit in the event shape \(3,\)"):
        Index(index).infer(Var("float", (3,)))


def test_index_two_ellipses() -> None:
    with pytest.raises(ValueError, match=r"only one"):
        Index([..., ...])


def test_index_repr() -> None:
    assert repr(Index([..., slice(1, None)])) == "Index(index=['...', '1:'])"


def test_index_configuration() -> None:
    op = Index([..., slice(1, None, 2), 0])
    assert Op.resolve(op.to_config()).to_config() == op.to_config()


@pytest.mark.parametrize(
    ("item", "expected"),
    [(..., "..."), (2, 2), (slice(None), ":"), (slice(1, -1), "1:-1"), (slice(0, 4, 2), "0:4:2")],
)
def test_encode_index(item: object, expected: object) -> None:
    assert _encode_index(item) == expected


@pytest.mark.parametrize("item", [1.5, None, slice(0.5, 2)])
def test_encode_index_incorrect_type(item: object) -> None:
    with pytest.raises(TypeError, match=r"index|Index|slice bound"):
        _encode_index(item)


@pytest.mark.parametrize(
    ("item", "expected"),
    [(2, 2), ("...", ...), (":", slice(None)), ("1:", slice(1, None)), (":4:2", slice(None, 4, 2))],
)
def test_decode_index(item: object, expected: object) -> None:
    assert _decode_index(item) == expected


@pytest.mark.parametrize("item", ["a", "1", "1:2:3:4"])
def test_decode_index_not_a_slice(item: str) -> None:
    with pytest.raises(ValueError, match=r"has to be an integer, a slice or"):
        _decode_index(item)


@pytest.mark.parametrize("item", ["::0", "::-1"])
def test_decode_index_step_not_positive(item: str) -> None:
    with pytest.raises(ValueError, match=r"step of a slice has to be positive"):
        _decode_index(item)


#####################################
#     Tests for _check_not_bool     #
#####################################


def test_check_not_bool_valid() -> None:
    _check_not_bool(Add(), "int")


def test_check_not_bool_incorrect() -> None:
    with pytest.raises(TypeError, match=r"Add does not support values of kind 'bool'"):
        _check_not_bool(Add(), "bool")


############################
#     Tests for invert     #
############################


@pytest.mark.parametrize(
    ("op", "inputs", "position"),
    [
        (Add(), [torch.tensor([1.0, -2.0]), torch.tensor([0.5, 3.0])], 0),
        (Add(), [torch.tensor([1.0]), torch.tensor([2.0]), torch.tensor([4.0])], 2),
        (Sub(), [torch.tensor([1.0, -2.0]), torch.tensor([0.5, 3.0])], 0),
        (Sub(), [torch.tensor([1.0, -2.0]), torch.tensor([0.5, 3.0])], 1),
        (Mul(), [torch.tensor([1.0, -2.0]), torch.tensor([0.5, -3.0])], 0),
        (Div(), [torch.tensor([1.0, -2.0]), torch.tensor([0.5, -3.0])], 0),
        (Neg(), [torch.tensor([1.0, -2.0])], 0),
    ],
    ids=["add", "add-three", "sub-first", "sub-second", "mul", "div", "neg"],
)
def test_invert_gives_the_input_and_the_derivative(
    op: Op, inputs: list[torch.Tensor], position: int
) -> None:
    source = inputs[position].clone().requires_grad_()
    output = op.apply(*inputs[:position], source, *inputs[position + 1 :])
    (gradient,) = torch.autograd.grad(output.sum(), source)
    given = [None if i == position else value for i, value in enumerate(inputs)]
    value, log_abs_det = op.invert(output.detach(), given)
    assert objects_are_allclose((value, log_abs_det), (source.detach(), gradient.abs().log()))


@pytest.mark.parametrize(
    ("op", "inputs"),
    [
        (Mul(), [None, torch.tensor([0.0])]),
        (Mul(), [None]),
        (Div(), [None, torch.tensor([0.0])]),
        (Div(), [torch.tensor([1.0]), None]),
        (Div(rounding_mode="floor"), [None, torch.tensor([2.0])]),
    ],
    ids=["zero-factor", "no-factor", "zero-divisor", "denominator", "rounding"],
)
def test_invert_impossible(op: Op, inputs: list) -> None:
    assert op.invert(torch.tensor([1.0]), inputs) is None
