from __future__ import annotations

import pytest
import torch

from startorch.core.field import Field
from startorch.core.var import Var
from startorch.op import Atan, Concat, LessEqual, Ndtr, Select, Stack, Sum, Where
from startorch.op.array import _common_kind, _known_shape

##########################
#     Tests for Atan     #
##########################


def test_atan() -> None:
    assert Atan().apply(torch.tensor([0.0])).tolist() == [0.0]


def test_atan_infer() -> None:
    assert Atan().infer(Field("int", (2,))) == Field("float", (2,))


############################
#     Tests for Concat     #
############################


def test_concat() -> None:
    assert Concat().apply(torch.tensor([[1]]), torch.tensor([[2, 3]])).tolist() == [[1, 2, 3]]


def test_concat_infer() -> None:
    fields = (Field("int", (2,)), Field("float", (3,)))
    assert Concat().infer(*fields) == Field("float", (5,))


def test_concat_infer_unknown_shape() -> None:
    assert Concat().infer(Field("int"), Field("int", (3,))) == Field("int")


def test_concat_infer_different_shapes() -> None:
    with pytest.raises(ValueError, match=r"only differ in their last dimension"):
        Concat().infer(Field("int", (2, 1)), Field("int", (3, 1)))


###############################
#     Tests for LessEqual     #
###############################


def test_less_equal() -> None:
    assert LessEqual().apply(torch.tensor([1, 2, 3]), torch.tensor([2, 2, 2])).tolist() == [1, 1, 0]


def test_less_equal_infer() -> None:
    assert LessEqual().infer(Field("float", (2, 1)), Field("float", (3,))) == Field("int", (2, 3))


def test_less_equal_infer_unknown_shape() -> None:
    assert LessEqual().infer(Field("float"), Field("float", (3,))) == Field("int")


def test_less_equal_categories() -> None:
    assert LessEqual().infer_categories() == 2


##########################
#     Tests for Ndtr     #
##########################


def test_ndtr() -> None:
    assert Ndtr().apply(torch.tensor([0.0])).tolist() == [0.5]


def test_ndtr_infer() -> None:
    assert Ndtr().infer(Field("float", (2,))) == Field("float", (2,))


############################
#     Tests for Select     #
############################


def test_select() -> None:
    assert Select(1).apply(torch.tensor([[1, 2]])).tolist() == [2]


def test_select_infer() -> None:
    assert Select(0).infer(Field("int", (3, 2))) == Field("int", (3,))


def test_select_infer_categories() -> None:
    assert Select(0).infer_categories(Var("int", (2,), categories=5)) == 5


def test_select_infer_unknown_shape() -> None:
    assert Select(0).infer(Field("int")) == Field("int")


@pytest.mark.parametrize("index", [-1, 2])
def test_select_infer_index_out_of_range(index: int) -> None:
    with pytest.raises(ValueError, match=r"`index` has to be in"):
        Select(index).infer(Field("int", (2,)))


def test_select_incorrect_index() -> None:
    with pytest.raises(TypeError, match=r"index"):
        Select(1.5)


###########################
#     Tests for Stack     #
###########################


def test_stack() -> None:
    assert Stack().apply(torch.tensor([1, 2]), torch.tensor([3, 4])).tolist() == [[1, 3], [2, 4]]


def test_stack_infer() -> None:
    assert Stack().infer(Field("int", (2,)), Field("int", (2,))) == Field("int", (2, 2))


def test_stack_infer_unknown_shape() -> None:
    assert Stack().infer(Field("int"), Field("int", ())) == Field("int")


def test_stack_infer_different_shapes() -> None:
    with pytest.raises(ValueError, match=r"same shape"):
        Stack().infer(Field("int", (2,)), Field("int", ()))


#########################
#     Tests for Sum     #
#########################


def test_sum() -> None:
    assert Sum().apply(torch.tensor([[1, 2], [3, 4]])).tolist() == [3, 7]


def test_sum_infer_bool() -> None:
    assert Sum().infer(Field("bool", (2, 3))) == Field("int", (2,))


def test_sum_infer_unknown_shape() -> None:
    assert Sum().infer(Field("float")) == Field("float")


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
    fields = (Field("int", ()), Field("float", (2,)), Field("int", ()))
    assert Where().infer(*fields) == Field("float", (2,))


def test_where_infer_unknown_shape() -> None:
    fields = (Field("int"), Field("int", (2,)), Field("int", ()))
    assert Where().infer(*fields) == Field("int")


def test_where_infer_incorrect_condition() -> None:
    fields = (Field("int", (3,)), Field("float", (2,)), Field("float", (2,)))
    with pytest.raises(ValueError, match=r"has to be the start of the shape"):
        Where().infer(*fields)


##################################
#     Tests for _known_shape     #
##################################


def test_known_shape() -> None:
    assert _known_shape(Field("float", (2, 3))) == (2, 3)


@pytest.mark.parametrize("shape", [None, (2, None)])
def test_known_shape_unknown(shape: tuple | None) -> None:
    assert _known_shape(Field("float", shape)) is None


##################################
#     Tests for _common_kind     #
##################################


def test_common_kind_same() -> None:
    assert _common_kind((Field("int"), Field("int"))) == "int"


def test_common_kind_different() -> None:
    assert _common_kind((Field("int"), Field("bool"))) == "float"
