from __future__ import annotations

import pytest
import torch

from startorch.core import Var
from startorch.core.var import combine_kinds, kind_of

#########################
#     Tests for Var     #
#########################


def test_var_default() -> None:
    assert Var("float") == Var("float", (), (), None)


def test_var_shape_list() -> None:
    assert Var("float", [2, 3]).shape == (2, 3)


def test_var_categories() -> None:
    assert Var("int", categories=3).categories == 3


@pytest.mark.parametrize("kind", ["double", None])
def test_var_incorrect_kind(kind: object) -> None:
    with pytest.raises(ValueError, match=r"kind"):
        Var(kind)


@pytest.mark.parametrize("shape", [3, "ab"])
def test_var_incorrect_shape_type(shape: object) -> None:
    with pytest.raises(TypeError, match=r"shape"):
        Var("float", shape)


def test_var_negative_dimension() -> None:
    with pytest.raises(ValueError, match=r"non-negative"):
        Var("float", (-1,))


def test_var_incorrect_categories_type() -> None:
    with pytest.raises(TypeError, match=r"categories"):
        Var("int", categories=2.0)


def test_var_zero_categories() -> None:
    with pytest.raises(ValueError, match=r"categories"):
        Var("int", categories=0)


def test_var_categories_of_floats() -> None:
    with pytest.raises(ValueError, match=r"Only integer values have categories"):
        Var("float", categories=2)


def test_var_axes() -> None:
    assert Var("float", axes="time").axes == ("time",)


def test_var_incorrect_axis() -> None:
    with pytest.raises(ValueError, match=r"has to be an identifier"):
        Var("float", axes=("a b",))


def test_var_incorrect_time() -> None:
    with pytest.raises(TypeError, match=r"time"):
        Var("float", time=1)


#############################
#     Tests for kind_of     #
#############################


@pytest.mark.parametrize(
    ("dtype", "kind"),
    [
        (torch.float16, "float"),
        (torch.float64, "float"),
        (torch.complex64, "float"),
        (torch.int8, "int"),
        (torch.long, "int"),
        (torch.bool, "bool"),
    ],
)
def test_kind_of(dtype: torch.dtype, kind: str) -> None:
    assert kind_of(dtype) == kind


###################################
#     Tests for combine_kinds     #
###################################


@pytest.mark.parametrize(
    ("kinds", "kind"),
    [
        (["bool"], "bool"),
        (["bool", "int"], "int"),
        (["int", "float", "bool"], "float"),
    ],
)
def test_combine_kinds(kinds: list, kind: str) -> None:
    assert combine_kinds([Var(value) for value in kinds]) == kind


def test_var_random_default() -> None:
    assert not Var("float").random


def test_var_random_is_not_compared() -> None:
    assert Var("float", random=True) == Var("float")


@pytest.mark.parametrize("role", ["input", "target", "latent", None])
def test_var_role(role: str | None) -> None:
    assert Var("float", role=role).role == role


def test_var_role_not_compared() -> None:
    assert Var("float", role="input") == Var("float", role="target")


def test_var_incorrect_role() -> None:
    with pytest.raises(ValueError, match=r"role"):
        Var("float", role="output")
