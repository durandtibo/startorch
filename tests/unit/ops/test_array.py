from __future__ import annotations

import pytest
import torch
from coola.equality import objects_are_equal

from startorch.core import Constant, Expr, Model, Op, Var
from startorch.ops import Atan, Concat, FullLike, LessEqual, Ndtr, Select, Stack, Sum, Where
from startorch.ops.array import _common_categories

##########################
#     Tests for Atan     #
##########################


def test_atan() -> None:
    assert Atan().apply(torch.tensor([0.0])).tolist() == [0.0]


def test_atan_infer() -> None:
    assert Atan().infer(Var("int", (2,))) == Var("float", (2,))


############################
#     Tests for Concat     #
############################


def test_concat() -> None:
    assert Concat().apply(torch.tensor([[1]]), torch.tensor([[2, 3]])).tolist() == [[1, 2, 3]]


def test_concat_infer() -> None:
    fields = (Var("int", (2,)), Var("float", (3,)))
    assert Concat().infer(*fields) == Var("float", (5,))


def test_concat_infer_different_shapes() -> None:
    with pytest.raises(ValueError, match=r"only differ in their last dimension"):
        Concat().infer(Var("int", (2, 1)), Var("int", (3, 1)))


##########################
#     Tests for Ndtr     #
##########################


def test_ndtr() -> None:
    assert Ndtr().apply(torch.tensor([0.0])).tolist() == [0.5]


def test_ndtr_infer() -> None:
    assert Ndtr().infer(Var("float", (2,))) == Var("float", (2,))


############################
#     Tests for Select     #
############################


def test_select() -> None:
    assert Select(1).apply(torch.tensor([[1, 2]])).tolist() == [2]


def test_select_infer() -> None:
    assert Select(0).infer(Var("int", (3, 2))) == Var("int", (3,))


def test_select_infer_categories() -> None:
    assert Select(0).infer(Var("int", (2,), categories=5)).categories == 5


@pytest.mark.parametrize("index", [-1, 2])
def test_select_infer_index_out_of_range(index: int) -> None:
    with pytest.raises(ValueError, match=r"`index` has to be in"):
        Select(index).infer(Var("int", (2,)))


def test_select_incorrect_index() -> None:
    with pytest.raises(TypeError, match=r"index"):
        Select(1.5)


###########################
#     Tests for Stack     #
###########################


def test_stack() -> None:
    assert Stack().apply(torch.tensor([1, 2]), torch.tensor([3, 4])).tolist() == [[1, 3], [2, 4]]


def test_stack_infer() -> None:
    assert Stack().infer(Var("int", (2,)), Var("int", (2,))) == Var("int", (2, 2))


def test_stack_infer_different_shapes() -> None:
    with pytest.raises(ValueError, match=r"same shape"):
        Stack().infer(Var("int", (2,)), Var("int", ()))


#########################
#     Tests for Sum     #
#########################


def test_sum() -> None:
    assert Sum().apply(torch.tensor([[1, 2], [3, 4]])).tolist() == [3, 7]


def test_sum_infer_bool() -> None:
    assert Sum().infer(Var("bool", (2, 3))) == Var("int", (2,))


###########################
#     Tests for Where     #
###########################


def test_where() -> None:
    assert Where().apply(
        torch.tensor([1, 0]), torch.tensor([1, 2]), torch.tensor([3, 4])
    ).tolist() == [1, 4]


def test_where_condition_of_the_first_dimension() -> None:
    values = Where().apply(torch.tensor([1, 0]), torch.zeros(2, 2), torch.ones(2, 2))
    assert values.tolist() == [[0.0, 0.0], [1.0, 1.0]]


def test_where_infer() -> None:
    fields = (Var("int", ()), Var("float", (2,)), Var("int", ()))
    assert Where().infer(*fields) == Var("float", (2,))


def test_where_infer_incorrect_condition() -> None:
    fields = (Var("int", (3,)), Var("float", (2,)), Var("float", (2,)))
    with pytest.raises(ValueError, match=r"has to be the start of the shape"):
        Where().infer(*fields)


@pytest.mark.parametrize(
    ("operation", "inputs", "output"),
    [
        (Concat(), [Var("int", (1,)), Var("bool", (1,))], Var("int", (2,))),
        (Stack(), [Var("int"), Var("bool")], Var("int", (2,))),
        (Where(), [Var("bool"), Var("int"), Var("bool")], Var("int")),
    ],
)
def test_combined_kind_infer(operation: Op, inputs: list[Var], output: Var) -> None:
    assert operation.infer(*inputs) == output


######################################
#     Tests for the event shapes     #
######################################


@pytest.mark.parametrize("num_examples", [0, 4])
@pytest.mark.parametrize(
    ("expr", "shape"),
    [
        (LessEqual()(Constant(torch.ones(3)), 0.5), (3,)),
        (LessEqual()(0.5, Constant(torch.ones(3))), (3,)),
        (LessEqual()(Constant(torch.ones(2, 3)), Constant(torch.ones(3))), (2, 3)),
        (Where()(1, Constant(torch.ones(3)), 0.0), (3,)),
        (Where()(1, 0.0, Constant(torch.ones(2, 3))), (2, 3)),
        (Where()(Constant(torch.ones(2)), Constant(torch.ones(2, 3)), Constant(0.0)), (2, 3)),
    ],
)
def test_event_shapes_of_expression(expr: Expr, shape: tuple, num_examples: int) -> None:
    assert expr.sample(num_examples).shape == (num_examples, *shape)


def test_less_equal_aligns_the_examples() -> None:
    model = Model({"x": Constant(torch.tensor([0.0, 1.0])), "y": LessEqual()("x", Constant(0.5))})
    assert objects_are_equal(model.sample(2)["y"], torch.tensor([[1, 0], [1, 0]]))


def test_where_compute_batch_aligns_the_examples() -> None:
    out = Where().compute_batch([torch.tensor([1, 0]), torch.tensor([1.0, 2.0]), torch.zeros(2, 2)])
    assert objects_are_equal(out, torch.tensor([[1.0, 1.0], [0.0, 0.0]]))


def test_concat_infer_scalar() -> None:
    with pytest.raises(ValueError, match=r"at least 1 event dimension"):
        Concat().infer(Var("float", (2,)), Var("float"))


@pytest.mark.parametrize("operation", [Concat(), Stack()])
def test_combined_categories(operation: Op) -> None:
    inputs = (Var("int", (1,), categories=2), Var("int", (1,), categories=3))
    assert operation.infer(*inputs).categories == 3


def test_where_categories() -> None:
    inputs = (Var("bool"), Var("int", categories=4), Var("int", categories=3))
    assert Where().infer(*inputs).categories == 4


@pytest.mark.parametrize(
    ("categories", "expected"), [([2], 2), ([2, 5], 5), ([2, None], None), ([None], None)]
)
def test_common_categories(categories: list, expected: int | None) -> None:
    variables = tuple(Var("int", categories=value) for value in categories)
    assert _common_categories(variables) == expected


##############################
#     Tests for FullLike     #
##############################


def test_full_like_apply() -> None:
    assert objects_are_equal(FullLike(0.5).apply(torch.tensor([1, 2])), torch.tensor([0.5, 0.5]))


def test_full_like_apply_integer() -> None:
    assert objects_are_equal(FullLike(2).apply(torch.zeros(2)), torch.tensor([2, 2]))


def test_full_like_dtype() -> None:
    assert FullLike(0.5).dtype == torch.get_default_dtype()


@pytest.mark.parametrize(("event_dims", "shape"), [(0, (2,)), (1, (2, 3)), (2, (2, 3, 4))])
def test_full_like_compute_batch_event_dims(event_dims: int, shape: tuple[int, ...]) -> None:
    out = FullLike(0.0, event_dims=event_dims).compute_batch([torch.ones(2, 3, 4)])
    assert out.shape == shape


def test_full_like_infer() -> None:
    assert FullLike(1).infer(Var("float", (3, 4))) == Var("int", (3, 4))


def test_full_like_infer_event_dims() -> None:
    assert FullLike(0.5, event_dims=1).infer(Var("int", (3, 4))) == Var("float", (3,))


def test_full_like_infer_too_many_event_dims() -> None:
    with pytest.raises(ValueError, match=r"less than 2 event dimensions"):
        FullLike(0.5, event_dims=2).infer(Var("float", (3,)))


def test_full_like_incorrect_fill_value() -> None:
    with pytest.raises(TypeError, match=r"fill_value"):
        FullLike("1")


def test_full_like_incorrect_event_dims() -> None:
    with pytest.raises(ValueError, match=r"event_dims"):
        FullLike(1.0, event_dims=-1)


def test_full_like_incorrect_event_dims_type() -> None:
    with pytest.raises(TypeError, match=r"event_dims"):
        FullLike(1.0, event_dims=1.5)


def test_concat_split() -> None:
    assert objects_are_equal(
        Concat().split(torch.tensor([[1, 2, 3]]), [(2,), (1,)]),
        [torch.tensor([[1, 2]]), torch.tensor([[3]])],
    )
