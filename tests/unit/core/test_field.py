from __future__ import annotations

import pytest
import torch

from startorch.core import Field
from startorch.core.field import (
    add_time,
    as_field,
    as_fields,
    check_value,
    combine_fields,
    concat_fields,
    kind_of,
    merge_fields,
    merge_specs,
)

###########################
#     Tests for Field     #
###########################


def test_field_defaults_are_unknown() -> None:
    assert Field() == Field(kind=None, shape=None, time=None)


def test_field_incorrect_kind() -> None:
    with pytest.raises(ValueError, match=r"kind must be one of"):
        Field("double")


@pytest.mark.parametrize("shape", [[1], (1.5,), (True,)])
def test_field_incorrect_shape_type(shape: object) -> None:
    with pytest.raises(TypeError, match=r"`shape` has to be a tuple"):
        Field(shape=shape)


def test_field_negative_dimension() -> None:
    with pytest.raises(ValueError, match=r"cannot be negative"):
        Field(shape=(-1,))


def test_field_incorrect_time() -> None:
    with pytest.raises(TypeError, match=r"`time` has to be a bool"):
        Field(time=1)


#############################
#     Tests for kind_of     #
#############################


@pytest.mark.parametrize(
    ("dtype", "kind"),
    [
        (torch.float32, "float"),
        (torch.float64, "float"),
        (torch.complex64, "float"),
        (torch.int64, "int"),
        (torch.uint8, "int"),
        (torch.bool, "bool"),
    ],
)
def test_kind_of(dtype: torch.dtype, kind: str) -> None:
    assert kind_of(dtype) == kind


##################################
#     Tests for merge_fields     #
##################################


def test_merge_fields_same() -> None:
    assert merge_fields([Field("int", (2,), True)] * 2) == Field("int", (2,), True)


def test_merge_fields_different() -> None:
    assert merge_fields([Field("int", (2,), True), Field("float", (3,), False)]) == Field()


def test_merge_fields_empty() -> None:
    assert merge_fields([]) == Field()


#################################
#     Tests for merge_specs     #
#################################


def test_merge_specs_tensors() -> None:
    assert merge_specs([Field("int"), Field("int", ())]) == Field("int")


def test_merge_specs_batches() -> None:
    specs = [{"b": Field("int"), "a": Field("int")}, {"b": Field("float")}]
    assert merge_specs(specs) == {"b": Field()}


def test_merge_specs_mixed() -> None:
    with pytest.raises(TypeError, match=r"cannot be merged"):
        merge_specs([Field(), {}])


#################################
#     Tests for check_value     #
#################################


@pytest.mark.parametrize(
    "field",
    [Field(), Field("float"), Field(shape=()), Field(shape=(3,)), Field(shape=(None, 3))],
)
def test_check_value_valid(field: Field) -> None:
    check_value(torch.zeros(2, 3), field, "value")


def test_check_value_incorrect_kind() -> None:
    with pytest.raises(TypeError, match=r"value has to be of kind 'int'"):
        check_value(torch.zeros(2), Field("int"), "value")


@pytest.mark.parametrize("shape", [(2,), (1, 2, 3), (3, None)])
def test_check_value_incorrect_shape(shape: tuple) -> None:
    with pytest.raises(ValueError, match=r"value has to end with the shape"):
        check_value(torch.zeros(2, 3), Field(shape=shape), "value")


##############################
#     Tests for add_time     #
##############################


def test_add_time_tensor() -> None:
    assert add_time(Field("int"), "Op") == Field("int", time=True)


def test_add_time_batch() -> None:
    assert add_time({"a": Field(time=True)}, "Op") == {"a": Field(time=True)}


def test_add_time_tensor_without_time() -> None:
    with pytest.raises(ValueError, match=r"Op needs a time axis, but the values have none"):
        add_time(Field(time=False), "Op")


def test_add_time_batch_without_time() -> None:
    with pytest.raises(ValueError, match=r"the values of 'a' have none"):
        add_time({"a": Field(time=False)}, "Op")


###################################
#     Tests for concat_fields     #
###################################


def test_concat_fields_single() -> None:
    assert concat_fields([Field("int", (2, 3))]) == Field("int", (2, 3))


def test_concat_fields_sums_the_features() -> None:
    assert concat_fields([Field("float", (1,)), Field("float", (2,))]) == Field("float", (3,))


@pytest.mark.parametrize("shape", [None, (), (None,), (2, 2)])
def test_concat_fields_unknown_shape(shape: tuple | None) -> None:
    assert concat_fields([Field(shape=(1,)), Field(shape=shape)]).shape is None


##############################
#     Tests for as_field     #
##############################


def test_as_field() -> None:
    assert as_field(Field("int")) == Field("int")


def test_as_field_batch() -> None:
    with pytest.raises(TypeError, match=r"Expected the description of a tensor"):
        as_field({"a": Field()})


###############################
#     Tests for as_fields     #
###############################


def test_as_fields() -> None:
    assert as_fields({"a": Field("int")}) == {"a": Field("int")}


def test_as_fields_tensor() -> None:
    with pytest.raises(TypeError, match=r"Expected the description of a batch"):
        as_fields(Field())


####################################
#     Tests for combine_fields     #
####################################


@pytest.mark.parametrize(
    ("kinds", "kind"),
    [
        (("float", None), "float"),
        (("int", "float"), "float"),
        (("int", None), None),
        (("int", "bool"), "int"),
        (("bool", "bool"), "bool"),
    ],
)
def test_combine_fields_kind(kinds: tuple, kind: str | None) -> None:
    assert combine_fields([Field(kind) for kind in kinds]).kind == kind
